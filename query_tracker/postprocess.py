"""
Inference-time postprocessing: QueryHead's per-query mask logits -> scored
per-instance video detections, for eval (AP/IoU) or visualization. Not used
during training -- VideoSetCriterion/ConsistentHungarianMatcher operate on
the raw per-query mask logits directly.

No class_head / no classification score. This model does binary object
SELECTION (keep/discard a query's predicted mask), not multi-class
recognition -- see query_head.py's and criterion.py's module docstrings for
the full investigation into why a learned classifier was removed entirely.
A query's keep/discard decision and its score are now both derived purely
from MASK CONFIDENCE (mask_confidence_scores below): how sharp/consistent
its own predicted foreground region is, not a separate learned prediction.
This mirrors SOLOv2/CondInst/YOLACT-style mask-quality scoring rather than
Mask2Former/DETR-style class-score scoring.
"""

import torch


def mask_confidence_scores(mask_logits: torch.Tensor, mask_threshold: float = 0.5) -> torch.Tensor:
    """Per-query confidence score: mean sigmoid probability over the pixels
    the query's OWN predicted mask calls foreground (i.e. sigmoid(logit) >
    mask_threshold), averaged over all T frames. A query that never predicts
    any foreground pixel in any frame (a genuinely empty/unused query, the
    common case for the ~198/200 queries with no real object to track) gets
    score 0.0 by definition, rather than an undefined/divide-by-zero mean --
    this is exactly the "no object" signal class_head used to provide, but
    derived from the mask prediction itself instead of a separate learned
    head. A query with a sharp, internally-consistent foreground region
    (most pixels inside its own predicted boundary are confidently
    foreground) scores close to 1.0; a query outputting diffuse/noisy logits
    (an untrained or genuinely uncertain query) scores low even where it
    does cross the threshold, because its own high-confidence pixels are a
    small fraction of its thresholded region.

    Args:
        mask_logits: (T, num_queries, H, W).
        mask_threshold: sigmoid probability threshold defining a query's own
            predicted foreground region (0.5, matches the threshold used to
            binarize the final kept masks -- see postprocess_query_predictions).

    Returns:
        (num_queries,) float in [0, 1].
    """
    probs = mask_logits.sigmoid()  # (T, Q, H, W)
    is_foreground = probs > mask_threshold

    fg_prob_sum = (probs * is_foreground).sum(dim=(0, 2, 3))  # (Q,)
    fg_pixel_count = is_foreground.sum(dim=(0, 2, 3)).float()  # (Q,)

    return torch.where(fg_pixel_count > 0, fg_prob_sum / fg_pixel_count.clamp(min=1), torch.zeros_like(fg_prob_sum))


def postprocess_query_predictions(
    mask_logits: torch.Tensor,
    mask_threshold: float = 0.5,
    keep_threshold: float = 0.5,
    category_id: int = 1,
) -> dict[str, torch.Tensor]:
    """
    Args:
        mask_logits: (T, num_queries, H, W).
        mask_threshold: sigmoid probability threshold for a foreground pixel,
            both for scoring (see mask_confidence_scores) and for the
            returned binary masks.
        keep_threshold: a query is kept as a detection if its mask
            confidence score (see mask_confidence_scores) exceeds this.
        category_id: the "labels" value assigned to every kept detection.
            MUST match the `category_id` field actually used in the
            dataset's annotations.json ("categories"/each annotation's
            "category_id" -- see ytvis_dataloader.py's docstring: this
            project ignores the real category taxonomy and forces every
            training label to a single internal class, but the RAW JSON
            still declares its own category_id, standard YTVIS/COCO
            convention being 1-indexed, i.e. 1 for a single-category
            dataset). CRITICAL: YTVOSeval (videomt_ytvisoeval.py) matches
            detections to ground truth PER CATEGORY -- a mismatch here means
            every detection silently fails to match ANY ground truth
            annotation regardless of mask quality, producing AP=0.0000 even
            for a pixel-perfect prediction. Verified directly: a synthetic
            perfect-mask detection with the previous hardcoded labels=0
            scored AP=0.000; the identical detection with category_id=1
            (matching this project's actual annotations.json convention)
            scored AP=1.000. This was the actual root cause of AP staying at
            exactly 0.0000 throughout the entire class-collapse investigation
            in memory -- independent of model quality, which is why no
            training-time fix ever moved it.

    Returns:
        dict with, for the KEPT queries only (mask_confidence_scores >
        keep_threshold), ordered by descending score:
          "scores": (num_kept,) float, that query's mask confidence score.
          "labels": (num_kept,) int64, always `category_id` -- this model
              has no learned class taxonomy (see module docstring), but the
              output value must still match the dataset's real category_id
              for AP scoring to work at all (see this function's category_id
              arg docs above).
          "masks": (num_kept, T, H, W) bool, per-frame binary masks.
    """
    num_frames, num_queries = mask_logits.shape[:2]

    scores = mask_confidence_scores(mask_logits, mask_threshold=mask_threshold)  # (Q,)
    keep = scores > keep_threshold

    if not keep.any():
        # Diagnostic for the "zero detections -> nan AP" case: distinguishes
        # "model just isn't confident yet" (max mask confidence well below
        # keep_threshold, expected early in training) from "something is
        # structurally wrong" (max mask confidence near 1.0 but still not
        # kept, which shouldn't be possible unless keep_threshold/scoring
        # bookkeeping is off somewhere).
        max_mask_confidence = scores.max().item() if scores.numel() else float("nan")
        return {
            "scores": scores.new_zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": mask_logits.new_zeros((0, num_frames, *mask_logits.shape[-2:]), dtype=torch.bool),
            "max_mask_confidence": max_mask_confidence,
        }

    kept_scores = scores[keep]
    kept_masks = (mask_logits[:, keep].sigmoid() > mask_threshold).permute(1, 0, 2, 3)  # (num_kept, T, H, W)

    order = torch.argsort(kept_scores, descending=True)
    return {
        "scores": kept_scores[order],
        "labels": torch.full((int(keep.sum()),), category_id, dtype=torch.int64),
        "masks": kept_masks[order],
    }

