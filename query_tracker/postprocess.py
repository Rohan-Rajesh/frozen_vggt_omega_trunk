"""
Inference-time postprocessing: QueryHead's per-query mask logits + class
logits -> scored per-instance video detections, for eval (AP/IoU) or
visualization. Not used during training -- VideoSetCriterion/
ConsistentHungarianMatcher operate on the raw per-query logits directly.

CLASSIFIER SCORING (classifier_scores below) -- see query_head.py's and
criterion.py's module docstrings ("CLASS_HEAD, TAKE TWO"/"CLASSIFIER, TAKE
TWO") for the full history: an earlier version of this model had NO
classifier (keep/discard derived purely from mask_confidence_scores below,
SOLOv2/YOLACT-style), after an even earlier learned classifier collapsed to
predicting no-object unconditionally. Mask-only scoring turned out to have
its own failure mode -- no notion of object identity, so the model learned
to produce confident, sharp, WRONG blobs freely (confirmed via debug_eval.py:
100+ false-positive detections per video on a real checkpoint, including on
a video with 0 GT tracks). A classifier was reintroduced, scoped specifically
to avoid the original collapse (conditioned on mask stats it can't
contradict without fighting a reliably-trained signal -- see
query_head.py's predict_class_logits) and now DRIVES the keep/discard
decision: `classifier_scores` (QueryHead.class_head's sigmoid output) is
what `keep_threshold` gates on, not mask_confidence_scores directly.
mask_confidence_scores is still computed (it's one of the classifier's own
input features, and remains useful as a diagnostic), but is no longer the
scoring function driving inference.

MASK NMS (mask_nms below)
-----------------------------------------------------------------------
Even with a classifier, nothing guarantees distinct queries won't
independently claim overlapping fragments of the same real object (or
overlapping copies of the same hallucination) -- mask_nms greedily keeps
the highest-scoring detection, discards any remaining detection whose IoU
against an already-kept detection exceeds nms_iou_threshold, and repeats --
standard greedy/Matrix-NMS-style suppression, applied here per-video over
the full (T, H, W) clip mask (union'd across frames, matching mask_iou's
convention in debug_eval.py). This was originally added while keep/discard
was mask-confidence-only (see the class-collapse investigation in memory
for the 183-196/200-kept-queries evidence that motivated it) and is kept
now as a general safety net against near-duplicate detections regardless of
what scores them.

MIN-AREA FILTER (min_area_pixels below)
-----------------------------------------------------------------------
Also originally added under mask-confidence-only scoring (a video with 0 GT
tracks still kept 104 detections post-NMS, scores up to 0.97, all
IoU=0.0000 -- see the class-collapse investigation in memory for the full
keep_threshold-sweep evidence that ruled out fixing this via threshold
alone). Filters out any kept detection whose total foreground pixel count
(summed over all T frames, matching debug_eval.py's pred_fg_pixels
convention) falls below this floor, applied BEFORE mask_nms. Kept as a
cheap additional safety net now that the classifier does the primary
scoring -- 0 disables it entirely.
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


def classifier_scores(class_logits: torch.Tensor) -> torch.Tensor:
    """Per-query keep score: QueryHead.class_head's sigmoid output, averaged
    over all T frames (a query stays matched/unmatched for a whole clip, see
    consistent_matcher.py, so its T per-frame class_logits should already
    agree closely -- averaging just smooths any residual per-frame noise).
    This is what keep_threshold gates on in postprocess_query_predictions --
    see module docstring ("CLASSIFIER SCORING") for why this replaced
    mask_confidence_scores as the keep/discard signal.

    Args:
        class_logits: (T, num_queries).

    Returns:
        (num_queries,) float in [0, 1].
    """
    return class_logits.sigmoid().mean(dim=0)


def mask_nms(masks: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """Greedy IoU-based NMS over per-video clip masks, applied AFTER
    keep_threshold filtering. See module docstring ("MASK NMS") for why this
    is needed: mask_confidence_scores alone lets many queries independently
    claim overlapping fragments of the same object, each individually
    "confident".

    Args:
        masks: (N, T, H, W) bool, already-kept detections for one video.
        scores: (N,) float, MUST already be sorted descending (matches
            postprocess_query_predictions' return order).
        iou_threshold: detections with IoU above this against an
            already-kept, higher-scoring detection are suppressed.

    Returns:
        (K,) int64 indices into masks/scores to keep, in descending-score
        order (K <= N).
    """
    n = masks.shape[0]
    device = masks.device
    if n == 0:
        return torch.zeros((0,), dtype=torch.int64, device=device)

    flat = masks.reshape(n, -1)  # (N, T*H*W) bool
    areas = flat.sum(dim=1).float()  # (N,)

    keep_indices: list[int] = []
    suppressed = torch.zeros(n, dtype=torch.bool, device=device)
    for i in range(n):
        if suppressed[i]:
            continue
        keep_indices.append(i)
        if len(keep_indices) == n:
            break
        remaining = ~suppressed
        remaining[: i + 1] = False
        if not remaining.any():
            break
        intersection = (flat[i : i + 1] & flat[remaining]).sum(dim=1).float()
        union = areas[i] + areas[remaining] - intersection
        iou = torch.where(union > 0, intersection / union, torch.zeros_like(union))
        newly_suppressed = iou > iou_threshold
        suppressed[remaining.nonzero(as_tuple=True)[0][newly_suppressed]] = True

    return torch.tensor(keep_indices, dtype=torch.int64, device=device)


def postprocess_query_predictions(
    mask_logits: torch.Tensor,
    class_logits: torch.Tensor,
    mask_threshold: float = 0.5,
    keep_threshold: float = 0.5,
    category_id: int = 1,
    nms_iou_threshold: float | None = 0.5,
    min_area_pixels: int = 0,
) -> dict[str, torch.Tensor]:
    """
    Args:
        mask_logits: (T, num_queries, H, W).
        class_logits: (T, num_queries) -- QueryHead.class_head's raw output
            (see module docstring, "CLASSIFIER SCORING"). Drives the
            keep/discard decision via classifier_scores; mask_logits alone
            (via mask_confidence_scores) no longer does.
        mask_threshold: sigmoid probability threshold for a foreground pixel,
            for the returned binary masks (and for mask_confidence_scores,
            still computed as a diagnostic even though it no longer gates
            keep/discard directly).
        keep_threshold: a query is kept as a detection if its classifier
            score (see classifier_scores) exceeds this.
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
        nms_iou_threshold: if not None, applies greedy mask_nms (see module
            docstring, "MASK NMS") to the keep_threshold-filtered
            detections, suppressing lower-scored detections whose
            clip-level mask IoU against a higher-scored kept detection
            exceeds this value (0.5 default). Pass None to disable NMS
            entirely (the old behavior, kept for debug_eval.py-style raw
            inspection of every query that clears keep_threshold before
            suppression).
        min_area_pixels: kept detections with fewer than this many total
            foreground pixels (summed over all T frames, see module
            docstring "MIN-AREA FILTER") are discarded, applied before
            mask_nms. 0 disables filtering entirely (the old behavior).

    Returns:
        dict with, for the KEPT queries only (classifier_scores >
        keep_threshold, then NMS-suppressed if nms_iou_threshold is not
        None), ordered by descending score:
          "scores": (num_kept,) float, that query's classifier score.
          "labels": (num_kept,) int64, always `category_id` -- this model
              has no learned class taxonomy (see module docstring), but the
              output value must still match the dataset's real category_id
              for AP scoring to work at all (see this function's category_id
              arg docs above).
          "masks": (num_kept, T, H, W) bool, per-frame binary masks.
          "query_indices": (num_kept,) int64, original query slots for callers
              that need to refine the selected queries from raw logits.
    """
    num_frames, num_queries = mask_logits.shape[:2]

    scores = classifier_scores(class_logits)  # (Q,)
    keep = scores > keep_threshold

    if not keep.any():
        # Diagnostic for the "zero detections -> nan AP" case: distinguishes
        # "model just isn't confident yet" (max classifier score well below
        # keep_threshold, expected early in training) from "something is
        # structurally wrong" (max classifier score near 1.0 but still not
        # kept, which shouldn't be possible unless keep_threshold/scoring
        # bookkeeping is off somewhere).
        max_class_score = scores.max().item() if scores.numel() else float("nan")
        return {
            "scores": scores.new_zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": mask_logits.new_zeros((0, num_frames, *mask_logits.shape[-2:]), dtype=torch.bool),
            "query_indices": torch.zeros((0,), dtype=torch.int64, device=mask_logits.device),
            "max_class_score": max_class_score,
        }

    kept_query_indices = torch.nonzero(keep, as_tuple=True)[0]
    kept_scores = scores[keep]
    kept_masks = (mask_logits[:, keep].sigmoid() > mask_threshold).permute(1, 0, 2, 3)  # (num_kept, T, H, W)

    if min_area_pixels > 0:
        areas = kept_masks.reshape(kept_masks.shape[0], -1).sum(dim=1)
        area_keep = areas >= min_area_pixels
        kept_scores = kept_scores[area_keep]
        kept_masks = kept_masks[area_keep]
        kept_query_indices = kept_query_indices[area_keep]

        if kept_scores.numel() == 0:
            # Every keep_threshold-cleared query was below min_area_pixels --
            # report the same diagnostic shape as the "nothing cleared
            # keep_threshold" case above so callers (e.g. run_inference's
            # zero-detection logging) don't need to special-case this path.
            return {
                "scores": kept_scores,
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": mask_logits.new_zeros((0, num_frames, *mask_logits.shape[-2:]), dtype=torch.bool),
                "query_indices": kept_query_indices,
                "max_class_score": scores.max().item(),
            }

    order = torch.argsort(kept_scores, descending=True)
    kept_scores = kept_scores[order]
    kept_masks = kept_masks[order]
    kept_query_indices = kept_query_indices[order]

    if nms_iou_threshold is not None:
        nms_order = mask_nms(kept_masks, kept_scores, iou_threshold=nms_iou_threshold)
        kept_scores = kept_scores[nms_order]
        kept_masks = kept_masks[nms_order]
        kept_query_indices = kept_query_indices[nms_order]

    return {
        "scores": kept_scores,
        "labels": torch.full((kept_scores.shape[0],), category_id, dtype=torch.int64),
        "masks": kept_masks,
        "query_indices": kept_query_indices,
    }

