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
- class_logits are LogitNorm'd (Wei et al., ICML 2022) before loss_ce's CE
  call: logits are rescaled to a fixed norm (CONFIG.criterion.
  logit_norm_temperature) rather than used raw. Added after real training
  runs showed a query with IoU=0.95 against its matched GT track (i.e.
  genuinely the right query, correctly localized -- confirmed via
  query_tracker/train.py's _matcher_quality_stats matcher-quality
  diagnostic) still had real_class_prob=0.0000, with class_logits magnitudes
  in the tens (e.g. [-11.5, 11.2]) and near-zero class_head gradient --
  classic logit-magnitude saturation (Wei et al.'s central finding: softmax
  CE has no mechanism bounding logit magnitude, so it keeps growing even
  once accuracy has stopped improving, eventually saturating softmax into a
  gradient-dead regime). LogitNorm decouples logit DIRECTION (what CE should
  train) from MAGNITUDE (what was growing unboundedly and unhelpfully) by
  normalizing before the softmax, without changing loss_ce's normalizer
  contract at all -- see loss_labels.
- loss_ce is FOCAL loss (Lin et al., RetinaNet) on top of the LogitNorm'd
  logits, not plain eos_coef-weighted CE. Added after LogitNorm alone (which
  fixes SATURATION -- exact-zero gradient from saturated softmax) was
  confirmed insufficient: a later real training run (iter 15220, after mask
  annealing had fully retired) still showed a well-matched query (IoU=0.83)
  getting only real_class_prob=0.0745 with UNSATURATED (small, bounded)
  logits -- i.e. the remaining collapse pressure is the ~150:1 raw
  no-object:real-class query imbalance itself, not saturation, which
  LogitNorm has no mechanism to address (it only bounds magnitude, it
  doesn't reweight the loss by class frequency or prediction confidence).
  Focal loss's (1-p_t)^gamma factor down-weights whichever examples the
  model is ALREADY confident about (correct or not), adapting during
  training rather than using one fixed eos_coef weight throughout. See the
  class-collapse investigation in memory.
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


def logit_norm(logits: torch.Tensor, temperature: float, eps: float = 1e-7) -> torch.Tensor:
    """Wei et al. (ICML 2022), "Mitigating Neural Network Overconfidence with
    Logit Normalization": rescales `logits` (..., C) to a fixed norm before
    softmax/CE, as `logits / (||logits||_2 * temperature)`. Decouples logit
    DIRECTION (which CE should be free to optimize -- it's what determines
    the predicted class) from MAGNITUDE (which plain softmax CE has no
    mechanism to bound: it keeps growing logit magnitude even after
    accuracy stops improving, eventually saturating softmax into a
    near-zero-gradient regime -- see module docstring for the concrete
    symptom this was added to fix). `temperature` sets the fixed norm's
    effective scale (smaller temperature -> larger effective logit
    magnitude after normalization -> sharper softmax); `eps` avoids
    division by zero for an all-zero logit vector (only possible at/near
    init before any bias has been learned)."""
    norm = logits.norm(p=2, dim=-1, keepdim=True)
    return logits / (norm * temperature + eps)


def focal_ce_loss(
    logits: torch.Tensor,
    target_classes: torch.Tensor,
    eos_coef: float,
    num_classes: int,
    gamma: float,
) -> torch.Tensor:
    """Multi-class focal loss (Lin et al., "Focal Loss for Dense Object
    Detection"), generalizing eos_coef-weighted CE: per-element loss is
    `-alpha_t * (1 - p_t)^gamma * log(p_t)`, where p_t is the model's own
    softmax probability for the TARGET class (computed from the ALREADY
    LogitNorm'd logits this is called on -- see loss_labels). The
    `(1 - p_t)^gamma` factor down-weights whichever examples the model is
    already confident about (correct or not) -- as class_head drifts toward
    confidently predicting no-object everywhere, the (very easy, very
    confident) no-object examples' gradient contribution shrinks
    automatically, leaving relatively more weight on the rare, still-hard
    real-class examples. eos_coef-weighted plain CE has no such adaptivity: a
    fixed per-class weight can't respond to how far collapse has already
    progressed (see module docstring).

    logits: (N, C) class logits (C = num_classes + 1, no-object last).
    target_classes: (N,) int64 target class indices.
    eos_coef: alpha_t for the no-object class (last index); 1.0 for every
        real class, matching eos_coef-weighted CE's own empty_weight scheme
        (kept as the ONLY static class weighting; gamma handles the rest).
    gamma: focusing parameter (CONFIG.criterion.focal_gamma).

    Returns (N,) per-element loss (NOT reduced/normalized -- the caller
    divides by its own accumulation-window-wide normalizer; see
    loss_labels/ce_normalizer_for).
    """
    log_probs = F.log_softmax(logits, dim=-1)
    target_log_prob = log_probs.gather(-1, target_classes.unsqueeze(-1)).squeeze(-1)  # (N,)
    p_t = target_log_prob.exp()

    alpha_t = torch.where(
        target_classes == num_classes,
        torch.full_like(target_log_prob, eos_coef),
        torch.ones_like(target_log_prob),
    )
    return -alpha_t * (1.0 - p_t).pow(gamma) * target_log_prob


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
        logit_norm_temperature: float = CONFIG.criterion.logit_norm_temperature,
        focal_gamma: float = CONFIG.criterion.focal_gamma,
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
            eos_coef: static alpha_t weight for the no-object class in focal
                loss (see focal_ce_loss/module docstring -- loss_ce is focal
                loss on LogitNorm'd logits, not plain eos_coef-weighted CE).
            logit_norm_temperature: LogitNorm's temperature (see logit_norm/
                module docstring) -- class_logits are rescaled to a fixed
                norm before loss_ce's focal-loss call.
            focal_gamma: focal loss's focusing parameter (see focal_ce_loss).
            losses: subset of {"labels", "masks"} to compute. Defaults to
                CONFIG.criterion.losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict if weight_dict is not None else default_weight_dict(num_aux_layers)
        self.eos_coef = eos_coef
        self.logit_norm_temperature = logit_norm_temperature
        self.focal_gamma = focal_gamma
        self.losses = losses if losses is not None else list(CONFIG.criterion.losses)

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
        """Classification loss: FOCAL loss (see focal_ce_loss) over
        num_classes + 1 (no-object included), computed on LogitNorm'd logits
        (see logit_norm/module docstring) -- LogitNorm bounds magnitude
        (prevents saturation), focal loss reweights by class/confidence
        (addresses the imbalance pressure itself); see module docstring for
        why both are needed together.

        targets[i]["labels"]: (num_gts,) int64. outputs["class_logits"]:
        (B, T, num_queries, num_classes + 1) -- every frame of a matched
        query is supervised with its track's (fixed) class label.

        Computed as sum(per-element focal loss) / ce_normalizer, where
        ce_normalizer is a plain ELEMENT COUNT (num_frames * num_queries per
        clip), NOT a class-weighted sum: focal loss's per-element weight
        (alpha_t * (1-p_t)^gamma) depends on the model's OWN predicted
        probability, which only exists after a forward pass. That breaks the
        "compute the window-wide normalizer with zero forward passes, before
        any video in the accumulation window has even run" property the
        two-pass accumulation scheme (see query_tracker/train.py) depends on
        for cross-video/cross-rank normalization. A plain element count has
        no such dependency (identical to num_masks' role for loss_mask/
        loss_dice -- a prediction-independent normalizer, just count-based
        rather than weighted-sum-based), so it's exposed via
        ce_normalizer_for exactly the same way as before, just with a
        different (simpler, prediction-independent) formula. ce_normalizer
        defaults to this call's own num_frames*num_queries*batch_size
        otherwise.
        """
        assert "class_logits" in outputs
        src_logits = outputs["class_logits"].float()  # (B, T, Q, C)
        src_logits = logit_norm(src_logits, self.logit_norm_temperature)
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

        per_element_focal = focal_ce_loss(
            src_logits.reshape(batch_size * num_frames * num_queries, num_classes),
            target_classes.reshape(batch_size * num_frames * num_queries),
            eos_coef=self.eos_coef,
            num_classes=self.num_classes,
            gamma=self.focal_gamma,
        )

        if ce_normalizer is None:
            ce_normalizer = float(batch_size * num_frames * num_queries)
        ce_normalizer = max(ce_normalizer, 1e-8)

        loss_ce = per_element_focal.sum() / ce_normalizer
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
        """Plain element count (num_frames * num_queries per clip, summed
        over `targets`) that `loss_labels` normalizes its focal-loss sum by
        -- computable with NO model forward pass and independent of
        num_gts/eos_coef (focal loss's per-element weight depends on the
        model's own predicted probability, which only exists after a
        forward pass -- see loss_labels' docstring for why a plain count is
        used instead of a class-weighted sum). Exposed so callers doing
        gradient accumulation (see query_tracker/train.py) can compute one
        window-wide total across several clips before any forward pass, the
        same way num_masks is computed.
        """
        return float(num_frames * num_queries * len(targets))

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
            f"logit_norm_temperature: {self.logit_norm_temperature}",
            f"focal_gamma: {self.focal_gamma}",
            f"num_points: {self.num_points}",
            f"oversample_ratio: {self.oversample_ratio}",
            f"importance_sample_ratio: {self.importance_sample_ratio}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

