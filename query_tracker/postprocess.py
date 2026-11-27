"""
Inference-time postprocessing: QueryHead's per-query box logits -> scored
per-instance video detections, for eval (AP/IoU) or visualization. Not used
during training -- VideoSetCriterion/ConsistentHungarianMatcher operate on
the raw per-query logits directly.

WHAT THIS MODULE DOES AND DOES NOT DECIDE
-----------------------------------------------------------------------
This module answers "is there a real object in this query slot, in this
window?" -- an OCCUPANCY question -- and NOT "is this object
reconstructable?". Those were the same decision until the per-frame
class_head was removed (see query_head.py's module docstring, "OBJECTNESS,
NOT RECONSTRUCTABILITY"); they are now deliberately separate, because they
happen at different times and over different spans:

  - Occupancy (here): gated by `objectness_scores` -- box_head's own
    objectness_logit, sigmoid'd and averaged over the window's frames,
    thresholded by keep_threshold. This MUST happen per-window, before
    tracks exist, because windowed inference (utils/visualize.py's
    _run_windowed_inference) runs 5-frame windows independently and only
    assembles tracks afterward -- there is no track to reason about yet.

  - Reconstructability (NOT here): scored once per ASSEMBLED track by
    track_class_head.TrackClassHead, after all windows are matched into
    full-video tracks. A whole-track classifier structurally cannot run
    inside a window.

So a detection surviving this module is a CANDIDATE object, not an
accepted one. Callers that need the reconstructability verdict must run
TrackClassHead on the assembled tracks themselves (see
utils/visualize.py's _run_windowed_inference, which does exactly this and
returns per-track scores alongside the boxes).

Historical note, since the naming changed: an earlier version of this
model had NO classifier at all (keep/discard derived purely from mask
confidence, SOLOv2/YOLACT-style), after an even earlier learned classifier
collapsed to predicting no-object unconditionally; a stats-conditioned
per-frame classifier was then reintroduced to drive keep/discard. Both are
gone. `objectness_scores` replaces that classifier's role here, and is now
supervised directly (criterion.py's loss_objectness) rather than trained
only indirectly as a conditioning input.

BOX NMS (box_nms below)
-----------------------------------------------------------------------
Even with a classifier, nothing guarantees distinct queries won't
independently claim the same real object (or overlapping copies of the same
hallucination) -- box_nms greedily keeps the highest-scoring detection,
discards any remaining detection whose IoU against an already-kept
detection exceeds nms_iou_threshold, and repeats -- standard greedy NMS,
applied here per-video over the full clip (box IoU averaged/unioned across
frames -- see box_nms's docstring for the exact convention). Kept as a
general safety net against near-duplicate detections regardless of what
scores them (this safety net predates the box conversion -- see git
history/criterion.py for the mask-era investigation that originally
motivated it).

MIN-AREA FILTER (min_box_area below)
-----------------------------------------------------------------------
Filters out any kept detection whose box area (in normalized [0,1]
coordinate units, averaged over frames where the box is present) falls
below this floor, applied BEFORE box_nms. Kept as a cheap additional safety
net now that the classifier does the primary scoring -- 0 disables it
entirely. Same rationale as the mask-era min_area_pixels filter (see
criterion.py's module docstring for the original investigation), ported to
box-area units.
"""

import torch


def objectness_scores(box_logits: torch.Tensor) -> torch.Tensor:
    """Per-query OCCUPANCY score: box_head's objectness_logit, sigmoid'd and
    averaged over the window's T frames. This is what keep_threshold gates
    on in postprocess_query_predictions.

    Averaging over frames is appropriate here (unlike for
    reconstructability, where a plain mean was exactly the problem -- see
    track_class_head.py's module docstring) because occupancy genuinely IS
    a per-frame property that each frame can answer on its own, and a query
    stays matched/unmatched for a whole window (see consistent_matcher.py),
    so its T per-frame objectness values should already agree closely --
    the mean just smooths residual per-frame noise rather than trying to
    synthesize a judgment no individual frame contained.

    Args:
        box_logits: (T, num_queries, 5) -- (cx, cy, w, h, objectness_logit).

    Returns:
        (num_queries,) float in [0, 1].
    """
    return box_logits[..., 4].sigmoid().mean(dim=0)


def box_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """Greedy IoU-based NMS over per-video clip boxes, applied AFTER
    keep_threshold filtering. See module docstring ("BOX NMS") for why this
    is needed.

    Args:
        boxes: (N, T, 4) in (x1, y1, x2, y2) (already converted from
            (cx, cy, w, h) by the caller -- see postprocess_query_
            predictions), already-kept detections for one video.
        scores: (N,) float, MUST already be sorted descending (matches
            postprocess_query_predictions' return order).
        iou_threshold: detections with IoU above this against an
            already-kept, higher-scoring detection are suppressed.

    Returns:
        (K,) int64 indices into boxes/scores to keep, in descending-score
        order (K <= N).
    """
    from query_tracker.matcher import generalized_box_iou  # local import: avoid a cycle at module load time

    n = boxes.shape[0]
    device = boxes.device
    if n == 0:
        return torch.zeros((0,), dtype=torch.int64, device=device)

    num_frames = boxes.shape[1]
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
        remaining_idx = remaining.nonzero(as_tuple=True)[0]

        # Per-frame IoU (only for frames both boxes are actually valid
        # boxes, i.e. non-degenerate positive width/height -- a frame where
        # either box is absent naturally has ~0 area and contributes ~0
        # IoU), averaged over frames -- a simple clip-level overlap summary,
        # analogous to the mask-era mask_nms's union-across-frames IoU
        # convention but computed per-frame then averaged (box IoU doesn't
        # have a natural "union across time" the way pixel masks did).
        ious = torch.zeros(remaining_idx.numel(), device=device)
        for t in range(num_frames):
            frame_iou = generalized_box_iou(boxes[i : i + 1, t], boxes[remaining_idx, t]).clamp(min=0)
            ious += frame_iou.squeeze(0)
        ious = ious / num_frames

        newly_suppressed = ious > iou_threshold
        suppressed[remaining_idx[newly_suppressed]] = True

    return torch.tensor(keep_indices, dtype=torch.int64, device=device)


def postprocess_query_predictions(
    box_logits: torch.Tensor,
    keep_threshold: float = 0.5,
    category_id: int = 1,
    nms_iou_threshold: float | None = 0.5,
    min_box_area: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Select CANDIDATE objects from one window's query predictions.

    See module docstring: the detections returned here passed an OCCUPANCY
    check only. Reconstructability is decided later, per assembled track,
    by track_class_head.TrackClassHead.

    Args:
        box_logits: (T, num_queries, 5) -- (cx, cy, w, h, objectness_logit)
            per query. objectness_logit drives the keep/discard decision
            here via objectness_scores.
        keep_threshold: a query is kept as a candidate detection if its
            objectness score (see objectness_scores) exceeds this.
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
            annotation regardless of box quality, producing AP=0.0000 even
            for a pixel-perfect prediction. See eval.py's/postprocess.py's
            git history for the investigation that originally established
            this (mask-era, but the mechanism is identical for boxes).
        nms_iou_threshold: if not None, applies greedy box_nms (see module
            docstring, "BOX NMS") to the keep_threshold-filtered detections,
            suppressing lower-scored detections whose clip-level box IoU
            against a higher-scored kept detection exceeds this value (0.5
            default). Pass None to disable NMS entirely.
        min_box_area: kept detections with average box area (normalized
            [0,1] coordinate units, over frames where the box is present)
            below this are discarded, applied before box_nms. 0 disables
            filtering entirely.

    Returns:
        dict with, for the KEPT queries only (objectness_scores >
        keep_threshold, then NMS-suppressed if nms_iou_threshold is not
        None), ordered by descending score:
          "scores": (num_kept,) float, that query's objectness score.
          "labels": (num_kept,) int64, always `category_id` -- this model
              has no learned class taxonomy (see module docstring), but the
              output value must still match the dataset's real category_id
              for AP scoring to work at all (see this function's category_id
              arg docs above).
          "boxes": (num_kept, T, 4) float, per-frame (x1, y1, x2, y2) boxes,
              clamped to [0,1].
          "query_indices": (num_kept,) int64, original query slots for callers
              that need to refine the selected queries from raw logits.
    """
    from query_tracker.matcher import box_cxcywh_to_xyxy  # local import: avoid a cycle at module load time

    num_frames, num_queries = box_logits.shape[:2]

    scores = objectness_scores(box_logits)  # (Q,)
    keep = scores > keep_threshold

    if not keep.any():
        # Diagnostic for the "zero detections -> nan AP" case: distinguishes
        # "model just isn't confident yet" (max objectness score well below
        # keep_threshold, expected early in training) from "something is
        # structurally wrong" (max objectness score near 1.0 but still not
        # kept, which shouldn't be possible unless keep_threshold/scoring
        # bookkeeping is off somewhere).
        max_class_score = scores.max().item() if scores.numel() else float("nan")
        return {
            "scores": scores.new_zeros((0,)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "boxes": box_logits.new_zeros((0, num_frames, 4)),
            "query_indices": torch.zeros((0,), dtype=torch.int64, device=box_logits.device),
            "max_class_score": max_class_score,
        }

    kept_query_indices = torch.nonzero(keep, as_tuple=True)[0]
    kept_scores = scores[keep]
    kept_boxes_cxcywh = box_logits[:, keep, :4].sigmoid().permute(1, 0, 2)  # (num_kept, T, 4), clamped [0,1]
    kept_boxes = box_cxcywh_to_xyxy(kept_boxes_cxcywh).clamp(min=0.0, max=1.0)  # (num_kept, T, 4)

    if min_box_area > 0:
        areas = (kept_boxes[..., 2] - kept_boxes[..., 0]).clamp(min=0) * (kept_boxes[..., 3] - kept_boxes[..., 1]).clamp(min=0)
        avg_areas = areas.mean(dim=1)  # (num_kept,)
        area_keep = avg_areas >= min_box_area
        kept_scores = kept_scores[area_keep]
        kept_boxes = kept_boxes[area_keep]
        kept_query_indices = kept_query_indices[area_keep]

        if kept_scores.numel() == 0:
            # Every keep_threshold-cleared query was below min_box_area --
            # report the same diagnostic shape as the "nothing cleared
            # keep_threshold" case above so callers (e.g. run_inference's
            # zero-detection logging) don't need to special-case this path.
            return {
                "scores": kept_scores,
                "labels": torch.zeros((0,), dtype=torch.int64),
                "boxes": box_logits.new_zeros((0, num_frames, 4)),
                "query_indices": kept_query_indices,
                "max_class_score": scores.max().item(),
            }

    order = torch.argsort(kept_scores, descending=True)
    kept_scores = kept_scores[order]
    kept_boxes = kept_boxes[order]
    kept_query_indices = kept_query_indices[order]

    if nms_iou_threshold is not None:
        nms_order = box_nms(kept_boxes, kept_scores, iou_threshold=nms_iou_threshold)
        kept_scores = kept_scores[nms_order]
        kept_boxes = kept_boxes[nms_order]
        kept_query_indices = kept_query_indices[nms_order]

    return {
        "scores": kept_scores,
        "labels": torch.full((kept_scores.shape[0],), category_id, dtype=torch.int64),
        "boxes": kept_boxes,
        "query_indices": kept_query_indices,
    }

