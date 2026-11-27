"""
Trimmed VideoSetCriterion: L1 + GIoU box regression loss + a binary
classification loss (see "CLASSIFIER" below), ported from VidEoMT's
criterion_videomt.py and converted from mask-based to box-based supervision
(see query_head.py's module docstring, "BOX REGRESSION, NOT MASK
PREDICTION", for why).

Adapted for this codebase (see the VidEoMT integration notes in memory):

- No detectron2.
- No distributed training support (is_dist_avail_and_initialized/
  get_world_size dropped) -- single-process training only, for now.
- Matcher is ConsistentHungarianMatcher (query_tracker/consistent_matcher.py),
  which returns exactly one (pred_idx, gt_idx) pair per clip (gt_idx indexes
  the GT track list, valid across all T frames -- see that module's
  docstring), not VidEoMT's per-flattened-frame duplicated indices. Losses
  are computed over ALL T frames for every matched (query, track) pair,
  using the GT track's full (T, 4) box stack (ABSENT_BOX_SENTINEL in frames
  the track is absent -- see ytvis_dataloader.py).
- outputs use this repo's own key names ("box_logits", not VidEoMT's
  "pred_boxes").
- No deep supervision/aux_outputs -- these existed in the mask-era design
  specifically to support EoMT-style masked attention's annealing
  curriculum (intermediate L2 blocks needed their own loss signal while
  attention was gated by evolving intermediate mask predictions). Box
  regression drops masked attention entirely (see query_head.py), so only
  the final L2 block's prediction is supervised.

NO CLASSIFICATION LOSS / NO class_head (removed entirely) -- HISTORICAL
-----------------------------------------------------------------------
An earlier version of this model had no classifier at all. A 2-class
softmax class_head was tried extensively and reproducibly collapsed to
predicting no-object for every query regardless of input, across every
loss-shape/regularization variant attempted: eos_coef sweeps
(0.1/0.05/0.01/0.001), LogitNorm (Wei et al., ICML 2022 -- direction-only
normalization is structurally broken for a 2-class head: any [-x,+x] logit
pair normalizes to the SAME fixed point regardless of x, permanently
capping trained-on confidence and zeroing class_head's gradient in exactly
the direction training pushes toward), focal loss (Lin et al., RetinaNet --
(1-p_t)^gamma AMPLIFIES gradient on uncertain examples rather than just
down-weighting confident ones, which under this task's severe class
imbalance collapsed output_queries itself to a single point shared across
all queries), and a dedicated stronger weight_decay on class_head alone
(still climbing unboundedly even at 60x the flat rate). The root cause:
under that imbalance, "always predict no-object" is the genuine
loss-minimizing solution for an INDEPENDENT learned classifier (one with no
structural link to any other reliably-trained signal), so no amount of loss
reweighting/regularization fixed it. class_head was removed entirely for a
period -- see the class-collapse investigation in memory for that history.

CLASSIFIER -- CONDITIONED ON BOX STATS, NOT FREE-FLOATING
-----------------------------------------------------------------------
Given the above, a classifier was reintroduced (query_head.py's class_head)
scoped so it can't repeat that first collapse: it's conditioned on
box-derived stats (including a learned objectness scalar, box_head's own
5th output) that the box branch already trains reliably, rather than a
fully independent `class_logit = Linear(query_embedding)` free to collapse
to a constant no-object output. See query_head.py's module docstring
("CLASS_HEAD -- CONDITIONED ON BOX STATS") for the full design and its
caveat: this conditioning approach was only ever CONFIRMED to work for the
mask-era version (mask-derived stats), and its port to box-derived stats
is unvalidated. NOTE: that stats-conditioned class_head has since been
REMOVED entirely -- see query_head.py's "OBJECTNESS, NOT
RECONSTRUCTABILITY". This section is retained as history for why a
free-floating classifier was avoided.

`num_queries` is kept low (20, down from VidEoMT's original 200 -- see
config.py's ModelConfig.num_queries docstring) for the same reason as
before: directly shrinking the no-object:real-class imbalance,
complementary to (not a substitute for) the classifier's structural fix.

UNMATCHED-QUERY SUPERVISION IS NOW loss_class'S JOB ALONE
-----------------------------------------------------------------------
The mask-era design needed loss_empty_mask/loss_empty_mask_peak (explicit
per-pixel BCE-toward-zero terms for unmatched queries' masks) because a
mask can be "diffuse" or contain "a small sharp confident blob" -- failure
modes with no analogue for a box. A 5-number box_logits output (cx, cy, w,
h, objectness_logit) has no comparable partially-wrong intermediate state:
either the classifier correctly reads objectness_logit as low-confidence
(loss_class's job), or it doesn't -- there's no separate "make the box
prediction itself look more like nothing" pressure to apply, since an
arbitrary box's coordinates carry no inherent "objectness" the way mask
pixel confidence does. This is a genuine simplification, but it also means
loss_class now carries the ENTIRE burden the mask-era design split across
three loss terms (loss_class + loss_empty_mask + loss_empty_mask_peak) --
if false-positive suppression regresses under box regression, this is the
one place to look, since there's no second line of defense the mask-era
design had.
"""

import torch
import torch.nn.functional as F
from torch import nn

from query_tracker.config import CONFIG
from query_tracker.matcher import batch_box_cost
from query_tracker.track_class_head import presence_from_gt_boxes, track_features_from_boxes
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL


def default_weight_dict() -> dict[str, float]:
    return {
        "loss_bbox": CONFIG.criterion.loss_bbox_weight,
        "loss_giou": CONFIG.criterion.loss_giou_weight,
        "loss_objectness": CONFIG.criterion.loss_objectness_weight,
        "loss_track_class": CONFIG.criterion.loss_track_class_weight,
    }


class VideoSetCriterion(nn.Module):
    """L1 + GIoU box regression, per-frame objectness, per-track class loss.

    Steps:
        1) Hungarian assignment between GT tracks and query predictions (via matcher).
        2) Supervise each matched (query, track) pair's box prediction over
           all T frames of the clip (loss_boxes).
        3) Supervise per-frame occupancy on every query slot, matched and
           unmatched (loss_objectness).
        4) Supervise per-TRACK reconstructability on matched tracks only
           (loss_track_class), via a TrackClassHead the caller supplies.

    Note (3) and (4) answer genuinely different questions and are split
    deliberately -- see query_head.py's "OBJECTNESS, NOT
    RECONSTRUCTABILITY" and track_class_head.py's module docstring.
    """

    def __init__(
        self,
        matcher: nn.Module,
        weight_dict: dict[str, float] | None = None,
        losses: list[str] | None = None,
    ) -> None:
        """
        Args:
            matcher: module computing a (pred_idx, gt_idx) assignment per clip
                (e.g. ConsistentHungarianMatcher).
            weight_dict: loss name -> relative weight (e.g. {"loss_bbox": 5,
                "loss_giou": 2}). Defaults to `default_weight_dict()`
                (CONFIG.criterion.loss_*_weight).
            losses: subset of {"boxes", "objectness", "track_class"}.
                Defaults to CONFIG.criterion.losses. Omitting "track_class"
                is the normal setting for PHASE 1 (box/objectness training
                with no TrackClassHead in the loop at all).
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict if weight_dict is not None else default_weight_dict()
        self.losses = losses if losses is not None else list(CONFIG.criterion.losses)
        # Plain reference, not a registered submodule -- see
        # set_track_class_head for why.
        object.__setattr__(self, "track_class_head", None)
        # Populated by loss_track_class for diagnostics (see there).
        object.__setattr__(self, "last_track_class_stats", None)

    def loss_boxes(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """L1 + GIoU box loss for MATCHED queries only (over all T frames of
        each matched (query, track) pair) -- standard DETR box loss. No
        unmatched-query term here; see module docstring, "UNMATCHED-QUERY
        SUPERVISION IS NOW loss_class'S JOB ALONE".

        targets[i]["boxes"]: (num_gts, T, 4) in (cx, cy, w, h), with
        ABSENT_BOX_SENTINEL marking frames where that instance isn't present
        -- frames marked absent are EXCLUDED from the loss (there is no GT
        box to regress toward there), unlike the mask-era design's implicit
        "absent = all-zero target" convention.

        num_empty_masks: unused here (box loss has no unmatched-query term)
        -- accepted for a uniform get_loss call signature across all loss_*
        methods.
        """
        assert "box_logits" in outputs
        # .sigmoid(): box_head's raw output is unbounded (see query_head.py),
        # while targets[i]["boxes"] is [0,1]-normalized -- computing L1/GIoU
        # between an unbounded prediction and a [0,1] target is meaningless
        # (confirmed as a real bug via a direct matcher unit test: an exact-
        # match query lost to an all-zero-logit query whose sigmoid(0)=0.5
        # happened to be closer in RAW logit space than the correct query's
        # own pre-sigmoid values -- consistent_matcher.py had the identical
        # bug, fixed alongside this one).
        src_boxes_all = outputs["box_logits"][..., :4].sigmoid()  # (B, T, Q, 4) -- drop objectness_logit

        src_boxes_list = []
        target_boxes_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            src_boxes_list.append(src_boxes_all[b, :, pred_idx].transpose(0, 1))  # (num_matched, T, 4)
            target_boxes_list.append(targets[b]["boxes"][gt_idx].to(src_boxes_all))  # (num_matched, T, 4)

        if not src_boxes_list:
            zero = src_boxes_all.sum() * 0.0
            return {"loss_bbox": zero, "loss_giou": zero}

        src_boxes = torch.cat(src_boxes_list, dim=0)  # (N, T, 4)
        target_boxes = torch.cat(target_boxes_list, dim=0)  # (N, T, 4)

        sentinel = torch.as_tensor(ABSENT_BOX_SENTINEL, dtype=target_boxes.dtype, device=target_boxes.device)
        present = (target_boxes != sentinel).any(dim=-1)  # (N, T)
        num_present = present.sum().clamp(min=1)

        src_flat = src_boxes.reshape(-1, 4)  # (N*T, 4)
        target_flat = target_boxes.reshape(-1, 4)  # (N*T, 4)
        present_flat = present.reshape(-1)  # (N*T,)

        src_present = src_flat[present_flat]
        target_present = target_flat[present_flat]

        if src_present.shape[0] == 0:
            zero = src_boxes_all.sum() * 0.0
            return {"loss_bbox": zero, "loss_giou": zero}

        loss_bbox = F.l1_loss(src_present, target_present, reduction="none").sum(dim=-1)  # (N_present,)

        cost_bbox, cost_giou = batch_box_cost(src_present, target_present)
        # batch_box_cost is pairwise (N, M) -- we only need the DIAGONAL
        # (each prediction against its own matched target), not a full
        # cross-cost matrix. Reusing the matcher's pairwise cost function
        # (rather than a separate elementwise implementation) keeps the
        # matching cost and the training loss using the exact same GIoU
        # definition, avoiding any drift between the two.
        loss_giou = cost_giou.diagonal()  # (N_present,) -- already (1 - GIoU)

        return {
            "loss_bbox": loss_bbox.sum() / num_masks,
            "loss_giou": loss_giou.sum() / num_masks,
        }

    def loss_objectness(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Per-frame, per-query OCCUPANCY loss on box_head's objectness_logit
        (box_logits[..., 4]).

        Targets:
          - UNMATCHED query slots -> 0 on every frame (no object here).
          - MATCHED query slots -> 1 on frames where the matched GT track is
            actually present (not ABSENT_BOX_SENTINEL), 0 on frames where it
            is absent. A clip-matched track genuinely is not there on frames
            it does not appear in, so teaching "always object" for the whole
            clip would be wrong.

        IMPORTANT -- this is deliberately LABEL-AGNOSTIC: a matched track
        counts as occupied regardless of whether it is CATEGORY_
        RECONSTRUCTABLE or CATEGORY_REJECTED. A rejected object is still a
        REAL object sitting in that query slot; the question "is something
        here" has the same answer either way. Whether that something is
        worth reconstructing is a separate question, asked once per track by
        loss_track_class. This split is the whole point of the redesign (see
        query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY") -- the old
        loss_labels conflated them and had to EXCLUDE rejected tracks
        entirely to avoid asserting something false, which meant rejected
        objects contributed no suppression signal at all.

        class_eos_coef down-weights the (more numerous) unmatched/no-object
        targets, mirroring VidEoMT's eos_coef. Matched terms normalize by
        num_masks, unmatched by num_empty_masks -- the same window-wide
        totals loss_boxes uses, so magnitudes stay comparable across
        gradient-accumulation windows.
        """
        assert "box_logits" in outputs
        objectness_all = outputs["box_logits"][..., 4]  # (B, T, Q)
        num_queries = objectness_all.shape[2]
        device = objectness_all.device

        matched_logits_list = []
        matched_targets_list = []
        empty_logits_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            # The matcher runs its Hungarian assignment via scipy on CPU and
            # returns CPU index tensors regardless of the model's device --
            # move them once here so every indexing op below is on-device
            # (a CPU tensor indexed by a CUDA bool mask raises).
            pred_idx = pred_idx.to(device)
            gt_idx = gt_idx.to(device)

            unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=device)
            if pred_idx.numel() > 0:
                unmatched_mask[pred_idx] = False
                matched_logits_list.append(objectness_all[b, :, pred_idx].transpose(0, 1))  # (num_matched, T)
                matched_boxes = targets[b]["boxes"][gt_idx]  # (num_matched, T, 4)
                sentinel = torch.as_tensor(
                    ABSENT_BOX_SENTINEL, dtype=matched_boxes.dtype, device=matched_boxes.device
                )
                present = (matched_boxes != sentinel).any(dim=-1)  # (num_matched, T)
                matched_targets_list.append(present.to(objectness_all.dtype))
            empty_logits_list.append(objectness_all[b, :, unmatched_mask].transpose(0, 1))

        # mean-over-T-frames first, THEN sum over queries, THEN divide by a
        # query-counting normalizer -- NOT flatten-sum-divide, which would
        # double-count every query T times relative to num_masks/
        # num_empty_masks (both count QUERIES, not query-frames). See
        # num_empty_masks_for.
        empty_logits = torch.cat(empty_logits_list, dim=0)  # (N_empty, T)
        empty_loss = F.binary_cross_entropy_with_logits(
            empty_logits, torch.zeros_like(empty_logits), reduction="none"
        )
        loss_empty = CONFIG.criterion.class_eos_coef * empty_loss.mean(dim=1).sum() / num_empty_masks

        if not matched_logits_list:
            return {"loss_objectness": loss_empty}

        matched_logits = torch.cat(matched_logits_list, dim=0)  # (N_matched, T)
        matched_target = torch.cat(matched_targets_list, dim=0)  # (N_matched, T)
        matched_loss = F.binary_cross_entropy_with_logits(matched_logits, matched_target, reduction="none")
        loss_matched = matched_loss.mean(dim=1).sum() / num_masks

        return {"loss_objectness": loss_matched + loss_empty}

    def loss_track_class(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Per-TRACK reconstructability loss: one BCE term per matched
        (query, GT track) pair for the whole clip -- NOT per frame.

        Requires `self.track_class_head` to have been set (see
        set_track_class_head). Raises if it hasn't, rather than silently
        skipping, because a missing head here means phase-2 training is
        quietly not training anything.

        Only MATCHED tracks contribute. Unmatched query slots are not
        scored at all: "is this reconstructable" is meaningless for a slot
        holding no object, and suppressing empty slots is loss_objectness'
        job. This is also what keeps the class balance healthy -- per
        track the measured split is ~3753 accepted : 3301 rejected, versus
        the severe imbalance the old per-query-per-frame formulation faced
        (see track_class_head.py's "WHY SO SMALL").

        Targets come from targets[b]["labels"]: 1 = CATEGORY_
        RECONSTRUCTABLE, 0 = CATEGORY_REJECTED (see ytvis_dataloader.py).
        Normalized by the number of matched tracks actually scored, NOT by
        num_masks -- unlike the box/objectness losses, this term's
        denominator and numerator range over exactly the same set, so a
        window-wide num_masks would systematically under-weight it in
        windows where some clips contributed no tracks.
        """
        if self.track_class_head is None:
            raise RuntimeError(
                "loss_track_class requires a TrackClassHead -- call "
                "criterion.set_track_class_head(head) before including "
                '"track_class" in `losses` (see VideoSetCriterion.__init__).'
            )

        box_logits_all = outputs["box_logits"]  # (B, T, Q, 5)
        device = box_logits_all.device

        logits_list = []
        targets_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            pred_idx = pred_idx.to(device)
            gt_idx = gt_idx.to(device)

            track_boxes = box_logits_all[b][:, pred_idx]  # (T, num_matched, 5)
            gt_boxes = targets[b]["boxes"][gt_idx]  # (num_matched, T, 4)
            present = presence_from_gt_boxes(gt_boxes)  # (T, num_matched)

            features = track_features_from_boxes(track_boxes, present)  # (T, num_matched, F)
            logits_list.append(self.track_class_head(features))  # (num_matched,)
            targets_list.append(targets[b]["labels"][gt_idx].to(box_logits_all.dtype))

        if not logits_list:
            # No matched tracks anywhere in this window (~10% of videos have
            # zero surviving GT tracks). Return a real zero tied to the graph
            # so .backward() still works under gradient accumulation.
            return {"loss_track_class": box_logits_all.sum() * 0.0}

        logits = torch.cat(logits_list, dim=0)  # (N_tracks,)
        track_targets = torch.cat(targets_list, dim=0)  # (N_tracks,)

        # Stash predictions for training diagnostics (train.py reads this).
        # Without it there is NO visibility into whether this head is
        # actually learning: the per-query "objectness" diagnostics report
        # box_head's frozen output, not this classifier, so a head stuck at
        # chance looks identical in the logs to one that is working.
        with torch.no_grad():
            probs = logits.sigmoid()
            pred_positive = probs > 0.5
            is_positive = track_targets > 0.5
            object.__setattr__(self, "last_track_class_stats", {
                "n": int(logits.numel()),
                "prob_mean": float(probs.mean()),
                "prob_pos_mean": float(probs[is_positive].mean()) if is_positive.any() else float("nan"),
                "prob_neg_mean": float(probs[~is_positive].mean()) if (~is_positive).any() else float("nan"),
                "accuracy": float((pred_positive == is_positive).float().mean()),
                "frac_positive_target": float(is_positive.float().mean()),
            })

        loss = F.binary_cross_entropy_with_logits(logits, track_targets, reduction="mean")
        return {"loss_track_class": loss}

    def set_track_class_head(self, head: nn.Module | None) -> None:
        """Attach (or detach) the TrackClassHead that loss_track_class uses.

        Deliberately NOT a constructor arg and NOT registered as a
        submodule: the head is owned by the model (QueryTracker), so
        registering it here too would make it appear twice in
        criterion.parameters(), double-count it in any optimizer built from
        the criterion, and duplicate it in checkpoints. Assigning through
        object.__setattr__ bypasses nn.Module's automatic submodule
        registration to keep this a plain reference.
        """
        object.__setattr__(self, "track_class_head", head)

    def get_loss(
        self,
        loss: str,
        outputs: dict,
        targets: list[dict],
        indices: list,
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        if loss == "boxes":
            return self.loss_boxes(outputs, targets, indices, num_masks, num_empty_masks)
        if loss == "objectness":
            return self.loss_objectness(outputs, targets, indices, num_masks, num_empty_masks)
        if loss == "track_class":
            return self.loss_track_class(outputs, targets, indices, num_masks, num_empty_masks)
        raise AssertionError(f"do you really want to compute {loss} loss?")

    def num_empty_masks_for(self, num_queries: int, targets: list[dict]) -> float:
        """sum(num_queries - min(num_queries, num_gts)) over `targets` --
        the total unmatched-query count loss_objectness will normalize its
        empty-query term by, computable with NO model forward pass (depends
        only on num_queries and each clip's GT track count, not on which
        queries end up matched or on any prediction content -- the matcher
        always matches min(num_queries, num_gts) queries in a clip, one per
        GT track, see consistent_matcher.py). Exposed so callers doing
        gradient accumulation (see query_tracker/train.py) can compute one
        window-wide total across several clips before any forward pass, the
        same way num_masks is computed.
        """
        total = 0.0
        for t in targets:
            num_matched = min(num_queries, len(t["boxes"]))
            total += num_queries - num_matched
        return total

    def forward(
        self,
        outputs: dict,
        targets: list[dict],
        num_masks: float | None = None,
        num_empty_masks: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict with "box_logits" (B, T, Q, 5).
            targets: list of length B, each a dict with "boxes" (num_gts, T,
                4) in (cx, cy, w, h), with ABSENT_BOX_SENTINEL marking
                absent frames.
            num_masks: loss_bbox/loss_giou normalizer. Defaults to this
                call's own sum(len(t["boxes"])) (correct for a real batch of
                B>1 clips in one call).
            num_empty_masks: loss_class's empty-query-term normalizer (see
                num_empty_masks_for). Defaults to this call's own total.

            Callers doing gradient accumulation over several separate
            per-clip forward/backward calls MUST pass BOTH normalizers
            explicitly, computed once over the whole accumulation window --
            see query_tracker/train.py's two-pass accumulation loop. Passing
            neither (the default) silently produces the wrong gradient under
            accumulation, because each call's local normalizer differs from
            the window-wide total whenever GT track counts vary across
            clips in the window.

        Returns:
            dict of loss name -> scalar tensor (loss_bbox/loss_giou/
            loss_class).
        """
        num_queries = outputs["box_logits"].shape[2]

        indices = self.matcher(outputs, targets)

        if num_masks is None:
            num_masks = sum(len(t["boxes"]) for t in targets)
        num_masks = max(num_masks, 1)

        if num_empty_masks is None:
            num_empty_masks = self.num_empty_masks_for(num_queries, targets)
        num_empty_masks = max(num_empty_masks, 1)

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks, num_empty_masks))

        return losses

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Criterion " + self.__class__.__name__
        body = [
            f"matcher: {self.matcher.__repr__()}",
            f"losses: {self.losses}",
            f"weight_dict: {self.weight_dict}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

