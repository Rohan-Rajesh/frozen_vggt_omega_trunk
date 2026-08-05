"""
Trimmed VideoSetCriterion: mask BCE + mask dice only, no classification loss,
no contrastive/multi-view-consistency losses, ported from VidEoMT's
criterion_videomt.py.

Adapted for this codebase (see the VidEoMT integration notes in memory):

- No detectron2. Point sampling (point_sample,
  get_uncertain_point_coords_with_randomness) is reimplemented in
  query_tracker/point_sampling.py rather than imported.
- No distributed training support (is_dist_avail_and_initialized/
  get_world_size dropped) -- single-process training only, for now.
- Matcher is ConsistentHungarianMatcher (query_tracker/consistent_matcher.py),
  which returns exactly one (pred_idx, gt_idx) pair per clip (gt_idx indexes
  the GT track list, valid across all T frames -- see that module's
  docstring), not VidEoMT's per-flattened-frame duplicated indices. Losses
  are computed over ALL T frames for every matched (query, track) pair,
  using the GT track's full (T, H, W) mask stack (all-zero in frames the
  track is absent) -- this matches VidEoMT's own loss_masks behavior exactly
  and needs no extra per-track active-span bookkeeping.
- outputs use this repo's own key names ("mask_logits", not VidEoMT's
  "pred_masks").
- Deep supervision (outputs["aux_outputs"], one dict per L2 block excluding
  the final one, only populated when mask annealing is enabled -- see
  query_head.py's run_l2_blocks/forward) reuses the FINAL layer's matcher
  indices for every aux layer rather than re-matching per layer, matching
  standard DETR/Mask2Former deep-supervision convention: intermediate
  predictions are supervised against whichever GT track the final layer
  matched that query to, since re-running Hungarian matching per layer would
  let different layers disagree on which query represents which track.

NO CLASSIFICATION LOSS / NO class_head (removed entirely)
-----------------------------------------------------------
This model does binary object SELECTION (keep/discard a query's mask), not
multi-class recognition -- see query_head.py's module docstring. A learned
class_head (2-class softmax: real object vs no-object) was tried extensively
and reproducibly collapsed to predicting no-object for every query
regardless of input, across every loss-shape/regularization variant
attempted: eos_coef sweeps (0.1/0.05/0.01/0.001), LogitNorm (Wei et al.,
ICML 2022 -- direction-only normalization is structurally broken for a
2-class head: any [-x,+x] logit pair normalizes to the SAME fixed point
regardless of x, permanently capping trained-on confidence and zeroing
class_head's gradient in exactly the direction training pushes toward),
focal loss (Lin et al., RetinaNet -- (1-p_t)^gamma AMPLIFIES gradient on
uncertain examples rather than just down-weighting confident ones, which
under this task's severe ~150:1 no-object:real-class query imbalance
collapsed output_queries itself to a single point shared across all
queries), and a dedicated stronger weight_decay on class_head alone (still
climbing unboundedly even at 60x the flat rate). The root cause: under that
imbalance, "always predict no-object" is the genuine loss-minimizing
solution for a learned classifier, so no amount of loss reweighting/
regularization fixed it. Keep/discard is now decided purely by MASK
CONFIDENCE (see postprocess.py's mask_confidence_scores) -- how sharp/
confident a query's own predicted mask is -- which trained well and
reliably throughout every run (IoU 0.75-0.95 on matched queries). See the
class-collapse investigation in memory for the full history.

EMPTY-MASK SUPERVISION FOR UNMATCHED QUERIES
-----------------------------------------------
Removing class_head created a new gap: loss_masks (see below) only ever
supervises MATCHED queries (the 1-3 per clip the matcher assigned to a real
GT track) -- the other ~197-199 unmatched queries get NO gradient of any
kind, so nothing ever trains them toward low mask confidence. Confirmed via
a real training run: unmatched queries scored mask_confidence_scores mean
0.44-0.68, with 74-99.5% of them clearing keep_threshold=0.5 -- since
postprocess.py's inference path scores and keeps all num_queries
independently with NO matcher involved, this floods every video with ~199
false-positive detections and fully explains AP staying at 0.000 despite
excellent matched-query IoU (0.75-0.95) during training. `loss_empty_mask`
(see loss_masks) fixes this directly: every UNMATCHED query is supervised
with a plain (not point-sampled -- see loss_masks' docstring for why) BCE
loss toward an all-ZERO target mask, giving it an explicit gradient-based
reason to predict low confidence, analogous in spirit to how class_head's
no-object label used to work but expressed as a mask target instead of a
class label.

MEAN-BCE ALONE WASN'T ENOUGH -- ADDED A TOP-K PEAK PENALTY
--------------------------------------------------------------
A later real run showed loss_empty_mask converging to a very small value
(~0.002-0.005) while unmatched queries' mask_confidence_scores (see
postprocess.py) STAYED HIGH -- frac > keep_threshold went from 0.13-0.52
back up to 0.60-0.87. The mechanism: `loss_empty_mask`'s mean-BCE-over-ALL-
pixels can be driven near zero by a query that's confidently background
almost everywhere, EVEN IF it keeps one small, sharp, confidently-foreground
blob -- the many correct background pixels dominate the mean and swamp the
few wrong ones. But mask_confidence_scores is computed over a DIFFERENT,
much smaller denominator (only the pixels that already cross
mask_threshold), so that same small confident blob scores high there. The
loss and the eval-time metric were measuring different things, so
minimizing one didn't fix the other. Fixed by adding `loss_empty_mask_peak`
(see loss_masks): a BCE-toward-zero penalty on the mean of each unmatched
query's TOP-K highest-probability pixels specifically (a soft proxy for "the
peak region a keep-threshold would fire on"), which directly penalizes
exactly the failure mode observed -- unlike the whole-mask mean, a small
confident blob can no longer hide.
"""

import torch
import torch.nn.functional as F
from torch import nn

from query_tracker.config import CONFIG
from query_tracker.point_sampling import (
    calculate_uncertainty,
    get_uncertain_point_coords_with_randomness,
    point_sample,
)


def default_weight_dict(num_aux_layers: int = 0) -> dict[str, float]:
    """num_aux_layers: len(outputs["aux_outputs"]) this criterion will see
    (0 when mask annealing is disabled/fully decayed, since QueryHead then
    returns no aux_outputs at all -- see query_head.py). Aux layers use
    CONFIG.criterion.aux_loss_weight for every loss term, per Mask2Former/
    EoMT convention (a single shared weight for all intermediate layers,
    typically equal to the final layer's own weight)."""
    weights = {
        "loss_mask": CONFIG.criterion.loss_mask_weight,
        "loss_dice": CONFIG.criterion.loss_dice_weight,
        "loss_empty_mask": CONFIG.criterion.loss_empty_mask_weight,
        "loss_empty_mask_peak": CONFIG.criterion.loss_empty_mask_peak_weight,
    }
    for i in range(num_aux_layers):
        for name in ("loss_mask", "loss_dice", "loss_empty_mask", "loss_empty_mask_peak"):
            weights[f"{name}_aux_{i}"] = CONFIG.criterion.aux_loss_weight
    return weights


def downsample_masks(masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """masks: (N, T, H, W) -> (N, T, size[0], size[1]), nearest-neighbor
    (preserves binary mask values, unlike bilinear/bicubic)."""
    num_gts, num_frames = masks.shape[:2]
    if num_gts == 0:
        return masks.new_zeros((0, num_frames, *size))
    flat = masks.reshape(num_gts * num_frames, 1, *masks.shape[-2:]).float()
    resized = F.interpolate(flat, size=size, mode="nearest")
    return resized.reshape(num_gts, num_frames, *size)


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float) -> torch.Tensor:
    """inputs, targets: (N, P). Returns a scalar."""
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float) -> torch.Tensor:
    """inputs, targets: (N, P). Returns a scalar."""
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / num_masks


def top_k_peak_ce_loss(inputs: torch.Tensor, k: int, num_masks: float) -> torch.Tensor:
    """inputs: (N, P) logits. For each of the N rows, computes the PER-PIXEL
    BCE-against-all-zero loss first, THEN averages only the top-`k` highest
    such per-pixel losses (equivalently: the k highest logits, since
    per-pixel BCE toward 0 is monotonic in the logit -- softplus(logit)).
    Directly penalizes a small, sharp, confidently-foreground region
    surviving within an otherwise background prediction -- see module
    docstring's "MEAN-BCE ALONE WASN'T ENOUGH" section for why
    sigmoid_ce_loss's whole-mask mean can't catch this (a small confident
    blob is invisible to a mean dominated by many correct background
    pixels).

    IMPORTANT: this averages the top-k PER-PIXEL LOSSES, not the top-k raw
    logits followed by a single BCE on their mean -- the latter is WRONG:
    mean(logits) of e.g. 20 pixels at +10 and 30 at -10 (k=50) is -2.0, which
    understates the blob's severity enormously, because averaging logits
    before the sigmoid nonlinearity lets confidently-wrong and confidently-
    right pixels cancel in logit space in a way that doesn't correspond to
    how confident/wrong the predictions actually are.

    `k` is clamped to each row's actual pixel count P (so this stays
    well-defined even for a tiny mask grid). Returns a scalar, sum over rows
    / num_masks (same normalizer convention as sigmoid_ce_loss/dice_loss)."""
    k = min(k, inputs.shape[1])
    per_pixel_loss = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )  # (N, P)
    top_k_loss = per_pixel_loss.topk(k, dim=1).values  # (N, k) -- picks the k WORST (highest-loss) pixels
    return top_k_loss.mean(dim=1).sum() / num_masks


class VideoSetCriterion(nn.Module):
    """Computes mask BCE + mask dice losses.

    Two steps:
        1) Hungarian assignment between GT tracks and query predictions (via matcher).
        2) Supervise each matched (query, track) pair's mask prediction over
           all T frames of the clip.
    """

    def __init__(
        self,
        matcher: nn.Module,
        weight_dict: dict[str, float] | None = None,
        losses: list[str] | None = None,
        num_points: int = CONFIG.criterion.num_points,
        oversample_ratio: float = CONFIG.criterion.oversample_ratio,
        importance_sample_ratio: float = CONFIG.criterion.importance_sample_ratio,
        num_aux_layers: int = 0,
        empty_mask_peak_k: int = CONFIG.criterion.empty_mask_peak_k,
    ) -> None:
        """
        Args:
            matcher: module computing a (pred_idx, gt_idx) assignment per clip
                (e.g. ConsistentHungarianMatcher).
            weight_dict: loss name -> relative weight (e.g. {"loss_mask": 1,
                "loss_dice": 1}). Defaults to `default_weight_dict(
                num_aux_layers)` (CONFIG.criterion.loss_*_weight plus
                CONFIG.criterion.aux_loss_weight for each of num_aux_layers
                aux layers).
            num_aux_layers: how many aux (intermediate L2 block) layers this
                criterion should expect/weight -- must match len(outputs[
                "aux_outputs"]) whenever mask annealing is enabled (i.e.
                l2_depth - 1; see query_head.py's run_l2_blocks). Only used
                to build the default weight_dict; ignored if weight_dict is
                passed explicitly.
            losses: subset of {"masks"} to compute. Defaults to
                CONFIG.criterion.losses.
            empty_mask_peak_k: number of highest-probability pixels averaged
                per unmatched query for loss_empty_mask_peak (see
                top_k_peak_ce_loss/module docstring).
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict if weight_dict is not None else default_weight_dict(num_aux_layers)
        self.losses = losses if losses is not None else list(CONFIG.criterion.losses)

        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.empty_mask_peak_k = empty_mask_peak_k

    def loss_masks(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Mask losses: point-sampled sigmoid BCE + dice for MATCHED queries
        (over all T frames of each matched (query, track) pair), plus two
        losses for UNMATCHED queries -- see module docstring's "EMPTY-MASK
        SUPERVISION" and "MEAN-BCE ALONE WASN'T ENOUGH" sections for why
        unmatched queries need explicit loss terms, and why one term alone
        (whole-mask mean BCE) wasn't sufficient:

        - loss_empty_mask: plain (not point-sampled) BCE toward an all-zero
          target over EVERY pixel. Not point-sampled: point sampling
          concentrates supervision on uncertain/boundary pixels of an
          ambiguous real object -- there is no such boundary for an all-zero
          target (every pixel has the same, unambiguous target), so a plain
          full-mask BCE is both simpler and correct here. Not paired with a
          dice loss: dice's numerator/denominator both degenerate toward the
          same trivial solution for an all-zero target (see dice_loss), so
          only BCE is used.
        - loss_empty_mask_peak: BCE toward zero on the mean of each
          unmatched query's top-k highest-probability pixels (see
          top_k_peak_ce_loss) -- catches a small, sharp, confidently-
          foreground region that loss_empty_mask's whole-mask mean can miss
          entirely (the many correct background pixels dominate that mean).

        targets[i]["masks"]: (num_gts, T, H, W), already at mask_logits'
        resolution (VideoSetCriterion.forward downsamples once and passes
        the same downsampled targets to both the matcher and this method).
        """
        assert "mask_logits" in outputs
        src_masks_all = outputs["mask_logits"]  # (B, T, Q, H, W)
        num_queries = src_masks_all.shape[2]

        src_masks_list = []
        target_masks_list = []
        empty_src_masks_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=src_masks_all.device)
            if pred_idx.numel() > 0:
                unmatched_mask[pred_idx] = False
                # (num_matched, T, H, W)
                src_masks_list.append(src_masks_all[b, :, pred_idx].transpose(0, 1))
                target_masks_list.append(targets[b]["masks"][gt_idx].to(src_masks_all))
            # (num_unmatched, T, H, W)
            empty_src_masks_list.append(src_masks_all[b, :, unmatched_mask].transpose(0, 1))

        empty_src_masks = torch.cat(empty_src_masks_list, dim=0)  # (N_empty, T, H, W)
        empty_flat = empty_src_masks.flatten(1)  # (N_empty, T*H*W) -- top-k considers the whole clip
        empty_target = torch.zeros_like(empty_flat)
        loss_empty_mask = sigmoid_ce_loss(empty_flat, empty_target, num_empty_masks)
        loss_empty_mask_peak = top_k_peak_ce_loss(empty_flat, self.empty_mask_peak_k, num_empty_masks)

        if not src_masks_list:
            zero = src_masks_all.sum() * 0.0
            return {
                "loss_mask": zero,
                "loss_dice": zero,
                "loss_empty_mask": loss_empty_mask,
                "loss_empty_mask_peak": loss_empty_mask_peak,
            }

        src_masks = torch.cat(src_masks_list, dim=0)  # (N, T, H, W)
        target_masks = torch.cat(target_masks_list, dim=0)  # (N, T, H, W)

        src_masks = src_masks.flatten(0, 1)[:, None]  # (N*T, 1, H, W)
        target_masks = target_masks.flatten(0, 1)[:, None]  # (N*T, 1, H, W)

        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks.to(torch.float32),
                calculate_uncertainty,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            point_labels = point_sample(target_masks, point_coords.to(target_masks), align_corners=False).squeeze(1)

        point_logits = point_sample(src_masks, point_coords.to(src_masks), align_corners=False).squeeze(1)

        return {
            "loss_mask": sigmoid_ce_loss(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss(point_logits, point_labels, num_masks),
            "loss_empty_mask": loss_empty_mask,
            "loss_empty_mask_peak": loss_empty_mask_peak,
        }

    def get_loss(
        self,
        loss: str,
        outputs: dict,
        targets: list[dict],
        indices: list,
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        if loss == "masks":
            return self.loss_masks(outputs, targets, indices, num_masks, num_empty_masks)
        raise AssertionError(f"do you really want to compute {loss} loss?")

    def num_empty_masks_for(self, num_queries: int, targets: list[dict]) -> float:
        """sum(num_queries - min(num_queries, num_gts)) over `targets` --
        the total unmatched-query count `loss_masks` will normalize
        loss_empty_mask by, computable with NO model forward pass (depends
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
            num_matched = min(num_queries, len(t["masks"]))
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
            outputs: dict with "mask_logits" (B, T, Q, H, W), and optionally
                "aux_outputs" (list of dicts, same key, one per L2 block
                excluding the final one -- see module docstring for how
                these are supervised).
            targets: list of length B, each a dict with "masks" (num_gts, T,
                H_full, W_full) at the dataloader's full image resolution --
                downsampled here (once) to mask_logits' (H, W) before being
                passed to the matcher and the loss functions, so both
                operate on identical targets.
            num_masks: loss_mask/loss_dice normalizer. Defaults to this
                call's own sum(len(t["masks"])) (correct for a real batch of
                B>1 clips in one call).
            num_empty_masks: loss_empty_mask normalizer (see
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
            dict of loss name -> scalar tensor. If outputs["aux_outputs"] is
            present and non-empty, also includes "loss_mask_aux_i"/
            "loss_dice_aux_i"/"loss_empty_mask_aux_i" for each aux layer i
            (0 == earliest L2 block), each already included in weight_dict
            lookup the same way as the final-layer losses (see
            default_weight_dict/CONFIG.criterion.aux_loss_weight).
        """
        mask_h, mask_w = outputs["mask_logits"].shape[-2:]
        num_queries = outputs["mask_logits"].shape[2]
        targets = [
            {"masks": downsample_masks(t["masks"], (mask_h, mask_w))} for t in targets
        ]

        indices = self.matcher(outputs, targets)

        if num_masks is None:
            num_masks = sum(len(t["masks"]) for t in targets)
        num_masks = max(num_masks, 1)

        if num_empty_masks is None:
            num_empty_masks = self.num_empty_masks_for(num_queries, targets)
        num_empty_masks = max(num_empty_masks, 1)

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks, num_empty_masks))

        # Deep supervision: same matcher indices as the final layer (see
        # module docstring for why aux layers are not re-matched), same
        # normalizers (already window-wide totals independent of which
        # layer's predictions are being scored).
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            for loss in self.losses:
                aux_losses = self.get_loss(loss, aux, targets, indices, num_masks, num_empty_masks)
                losses.update({f"{k}_aux_{i}": v for k, v in aux_losses.items()})

        return losses

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Criterion " + self.__class__.__name__
        body = [
            f"matcher: {self.matcher.__repr__()}",
            f"losses: {self.losses}",
            f"weight_dict: {self.weight_dict}",
            f"num_points: {self.num_points}",
            f"oversample_ratio: {self.oversample_ratio}",
            f"importance_sample_ratio: {self.importance_sample_ratio}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

