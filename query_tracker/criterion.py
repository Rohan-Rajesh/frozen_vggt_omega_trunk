"""
Trimmed VideoSetCriterion: classification CE + mask BCE + mask dice only, no
contrastive/multi-view-consistency losses, ported from VidEoMT's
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
- outputs use this repo's own key names ("class_logits", "mask_logits"),
  not VidEoMT's ("pred_logits", "pred_masks").
- Deep supervision (outputs["aux_outputs"], one dict per L2 block excluding
  the final one, only populated when mask annealing is enabled -- see
  query_head.py's run_l2_blocks/forward) reuses the FINAL layer's matcher
  indices for every aux layer rather than re-matching per layer, matching
  standard DETR/Mask2Former deep-supervision convention: intermediate
  predictions are supervised against whichever GT track the final layer
  matched that query to, since re-running Hungarian matching per layer would
  let different layers disagree on which query represents which track.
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
        "loss_ce": CONFIG.criterion.loss_ce_weight,
        "loss_mask": CONFIG.criterion.loss_mask_weight,
        "loss_dice": CONFIG.criterion.loss_dice_weight,
    }
    for i in range(num_aux_layers):
        for name in ("loss_ce", "loss_mask", "loss_dice"):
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


class VideoSetCriterion(nn.Module):
    """Computes classification CE + mask BCE + mask dice losses.

    Two steps:
        1) Hungarian assignment between GT tracks and query predictions (via matcher).
        2) Supervise each matched (query, track) pair's class/mask predictions
           over all T frames of the clip.
    """

    def __init__(
        self,
        matcher: nn.Module,
        num_classes: int = CONFIG.criterion.num_classes,
        weight_dict: dict[str, float] | None = None,
        eos_coef: float = CONFIG.criterion.eos_coef,
        losses: list[str] | None = None,
        num_points: int = CONFIG.criterion.num_points,
        oversample_ratio: float = CONFIG.criterion.oversample_ratio,
        importance_sample_ratio: float = CONFIG.criterion.importance_sample_ratio,
        num_aux_layers: int = 0,
    ) -> None:
        """
        Args:
            matcher: module computing a (pred_idx, gt_idx) assignment per clip
                (e.g. ConsistentHungarianMatcher).
            num_classes: number of real object categories, excluding no-object.
                class_head must output num_classes + 1 logits.
            weight_dict: loss name -> relative weight (e.g. {"loss_ce": 1,
                "loss_mask": 1, "loss_dice": 1}). Defaults to
                `default_weight_dict(num_aux_layers)` (CONFIG.criterion.
                loss_*_weight plus CONFIG.criterion.aux_loss_weight for each
                of num_aux_layers aux layers).
            num_aux_layers: how many aux (intermediate L2 block) layers this
                criterion should expect/weight -- must match len(outputs[
                "aux_outputs"]) whenever mask annealing is enabled (i.e.
                l2_depth - 1; see query_head.py's run_l2_blocks). Only used
                to build the default weight_dict; ignored if weight_dict is
                passed explicitly.
            eos_coef: classification weight for the no-object class.
            losses: subset of {"labels", "masks"} to compute. Defaults to
                CONFIG.criterion.losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict if weight_dict is not None else default_weight_dict(num_aux_layers)
        self.eos_coef = eos_coef
        self.losses = losses if losses is not None else list(CONFIG.criterion.losses)

        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

    def loss_labels(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        ce_normalizer: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Classification loss (CE over num_classes + 1, no-object included).

        targets[i]["labels"]: (num_gts,) int64. outputs["class_logits"]:
        (B, T, num_queries, num_classes + 1) -- every frame of a matched
        query is supervised with its track's (fixed) class label.

        Computed as sum(weight[target] * per-element CE) / ce_normalizer,
        NOT F.cross_entropy's built-in weighted-mean reduction. The built-in
        reduction divides by sum(weight[target]) *within that single call* --
        under gradient accumulation, different videos have different label
        compositions (no-object vs. real-class counts), so that per-call
        denominator varies video to video, and per-video means do NOT sum to
        the same gradient a single joint-batch weighted mean would produce
        (verified empirically: this was a real, reproducible mismatch, not
        just the mask losses' num_masks issue). ce_normalizer plays the same
        role as num_masks does for loss_mask/loss_dice: pass the
        accumulation-window-wide sum(weight[target]) total explicitly under
        accumulation (see query_tracker/train.py); defaults to this call's
        own sum(weight[target]) otherwise.
        """
        assert "class_logits" in outputs
        src_logits = outputs["class_logits"].float()  # (B, T, Q, C)
        batch_size, num_frames, num_queries, num_classes = src_logits.shape

        target_classes = torch.full(
            (batch_size, num_queries), self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        for b, (pred_idx, gt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            labels_b = targets[b]["labels"].to(src_logits.device)
            valid_mask = (labels_b >= 0) & (labels_b < self.num_classes)
            safe_labels = torch.where(
                valid_mask, labels_b, torch.full_like(labels_b, self.num_classes)
            )
            target_classes[b, pred_idx] = safe_labels[gt_idx]

        # Broadcast the (fixed per clip) target class to every frame.
        target_classes = target_classes.unsqueeze(1).expand(batch_size, num_frames, num_queries)

        per_element_ce = F.cross_entropy(
            src_logits.reshape(batch_size * num_frames, num_queries, num_classes).transpose(1, 2),
            target_classes.reshape(batch_size * num_frames, num_queries),
            self.empty_weight,
            reduction="none",
        )  # (B*T, Q)
        element_weight = self.empty_weight[target_classes.reshape(batch_size * num_frames, num_queries)]

        if ce_normalizer is None:
            ce_normalizer = element_weight.sum().item()
        ce_normalizer = max(ce_normalizer, 1e-8)

        loss_ce = per_element_ce.sum() / ce_normalizer
        return {"loss_ce": loss_ce}

    def loss_masks(
        self, outputs: dict, targets: list[dict], indices: list[tuple[torch.Tensor, torch.Tensor]], num_masks: float
    ) -> dict[str, torch.Tensor]:
        """Mask losses: point-sampled sigmoid BCE + dice, over all T frames
        of each matched (query, track) pair.

        targets[i]["masks"]: (num_gts, T, H, W), already at mask_logits'
        resolution (VideoSetCriterion.forward downsamples once and passes
        the same downsampled targets to both the matcher and this method).
        """
        assert "mask_logits" in outputs
        src_masks_all = outputs["mask_logits"]  # (B, T, Q, H, W)

        src_masks_list = []
        target_masks_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            # (num_matched, T, H, W)
            src_masks_list.append(src_masks_all[b, :, pred_idx].transpose(0, 1))
            target_masks_list.append(targets[b]["masks"][gt_idx].to(src_masks_all))

        if not src_masks_list:
            zero = src_masks_all.sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}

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
        }

    def ce_normalizer_for(self, num_frames: int, num_queries: int, targets: list[dict]) -> float:
        """sum(empty_weight[target_class]) that `loss_labels` would compute
        for this (outputs shape, targets) combination -- computable with NO
        model forward pass, since it depends only on (num_frames,
        num_queries, num_gts per clip, eos_coef), not on which specific
        queries end up matched or on any prediction content (verified: two
        different matched-index sets with the same num_gts give the same
        sum). Exposed so callers doing gradient accumulation (see
        query_tracker/train.py) can compute one window-wide total across
        several clips before any forward pass, the same way num_masks is
        computed -- see loss_labels' docstring for why this must be shared
        across an accumulation window rather than recomputed per clip.
        """
        total = 0.0
        for t in targets:
            num_matched = min(num_queries, len(t["labels"]))
            num_unmatched = num_queries - num_matched
            total += num_frames * (num_matched * 1.0 + num_unmatched * self.eos_coef)
        return total

    def get_loss(
        self,
        loss: str,
        outputs: dict,
        targets: list[dict],
        indices: list,
        num_masks: float,
        ce_normalizer: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if loss == "labels":
            return self.loss_labels(outputs, targets, indices, num_masks, ce_normalizer=ce_normalizer)
        if loss == "masks":
            return self.loss_masks(outputs, targets, indices, num_masks)
        raise AssertionError(f"do you really want to compute {loss} loss?")

    def forward(
        self,
        outputs: dict,
        targets: list[dict],
        num_masks: float | None = None,
        ce_normalizer: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict with "class_logits" (B, T, Q, C) and "mask_logits"
                (B, T, Q, H, W), and optionally "aux_outputs" (list of dicts,
                same two keys each, one per L2 block excluding the final one
                -- see module docstring for how these are supervised).
            targets: list of length B, each a dict with "labels" (num_gts,)
                and "masks" (num_gts, T, H_full, W_full) at the dataloader's
                full image resolution -- downsampled here (once) to
                mask_logits' (H, W) before being passed to the matcher and
                the loss functions, so both operate on identical targets.
            num_masks: loss_mask/loss_dice normalizer. Defaults to this
                call's own sum(len(t["labels"])) (correct for a real batch of
                B>1 clips in one call).
            ce_normalizer: loss_ce normalizer (see loss_labels' docstring for
                why F.cross_entropy's built-in weighted-mean reduction is
                NOT used here). Defaults to this call's own total via
                `ce_normalizer_for`.

            Callers doing gradient accumulation over several separate
            per-clip forward/backward calls MUST pass BOTH normalizers
            explicitly, computed once over the whole accumulation window
            (via `ce_normalizer_for` and sum(len(labels)) respectively) --
            see query_tracker/train.py's two-pass accumulation loop. Passing
            neither (the default) silently produces the wrong gradient under
            accumulation, because each call's local normalizer differs from
            the window-wide total whenever GT track counts vary across
            clips in the window.

        Returns:
            dict of loss name -> scalar tensor. If outputs["aux_outputs"] is
            present and non-empty, also includes "loss_ce_aux_i"/
            "loss_mask_aux_i"/"loss_dice_aux_i" for each aux layer i (0 ==
            earliest L2 block), each already included in weight_dict lookup
            the same way as the final-layer losses (see
            aux_default_weight_dict/CONFIG.criterion.aux_loss_weight).
        """
        mask_h, mask_w = outputs["mask_logits"].shape[-2:]
        targets = [
            {"labels": t["labels"], "masks": downsample_masks(t["masks"], (mask_h, mask_w))} for t in targets
        ]

        indices = self.matcher(outputs, targets)

        if num_masks is None:
            num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = max(num_masks, 1)

        if ce_normalizer is None and "labels" in self.losses:
            num_frames, num_queries = outputs["class_logits"].shape[1:3]
            ce_normalizer = self.ce_normalizer_for(num_frames, num_queries, targets)

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks, ce_normalizer=ce_normalizer))

        # Deep supervision: same matcher indices as the final layer (see
        # module docstring for why aux layers are not re-matched), same
        # normalizers (num_masks/ce_normalizer are already window-wide totals
        # independent of which layer's predictions are being scored).
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            for loss in self.losses:
                aux_losses = self.get_loss(loss, aux, targets, indices, num_masks, ce_normalizer=ce_normalizer)
                losses.update({f"{k}_aux_{i}": v for k, v in aux_losses.items()})

        return losses

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Criterion " + self.__class__.__name__
        body = [
            f"matcher: {self.matcher.__repr__()}",
            f"losses: {self.losses}",
            f"weight_dict: {self.weight_dict}",
            f"num_classes: {self.num_classes}",
            f"eos_coef: {self.eos_coef}",
            f"num_points: {self.num_points}",
            f"oversample_ratio: {self.oversample_ratio}",
            f"importance_sample_ratio: {self.importance_sample_ratio}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

