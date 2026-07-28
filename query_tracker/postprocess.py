"""
Inference-time postprocessing: QueryHead's per-query class/mask logits ->
scored per-instance video detections, for eval (AP/IoU) or visualization.
Not used during training -- VideoSetCriterion/ConsistentHungarianMatcher
operate on the raw per-query logits directly.

Mirrors standard Mask2Former/VidEoMT-style postprocessing: a query is kept
as a detection if its argmax class isn't the no-object class; its score is
that class's softmax probability, and its mask is sigmoid(mask_logits) >
mask_threshold, applied per frame across the whole clip (a query's mask
"track" is its mask in every frame, all-zero in frames it isn't confidently
present -- this mirrors how VideoSetCriterion supervises masks over all T
frames per matched query, see criterion.py).
"""

import torch


def postprocess_query_predictions(
    class_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    mask_threshold: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Args:
        class_logits: (T, num_queries, num_classes + 1) -- no-object is the
            LAST class index (matches VideoSetCriterion's convention).
        mask_logits: (T, num_queries, H, W).
        mask_threshold: sigmoid probability threshold for a foreground pixel.

    Returns:
        dict with, for the KEPT queries only (those whose argmax class is
        not no-object), ordered by descending score:
          "scores": (num_kept,) float, softmax prob of the predicted class.
          "labels": (num_kept,) int64, predicted class index (0-indexed,
              excludes the no-object class).
          "masks": (num_kept, T, H, W) bool, per-frame binary masks.
    """
    num_frames, num_queries, num_classes = class_logits.shape
    no_object_class = num_classes - 1

    # A query's class prediction is fixed for the whole clip in this
    # architecture (one Hungarian match per track, broadcast across frames --
    # see ConsistentHungarianMatcher/criterion.py), so use the mean logits
    # across frames rather than picking an arbitrary single frame.
    mean_class_logits = class_logits.mean(dim=0)  # (num_queries, num_classes)
    probs = mean_class_logits.softmax(dim=-1)
    scores, labels = probs.max(dim=-1)  # (num_queries,)

    keep = labels != no_object_class
    if not keep.any():
        # Diagnostic for the "zero detections -> nan AP" case: distinguishes
        # "model just isn't confident yet" (max real-class prob well below
        # 0.5, expected early in training -- see the postprocessing
        # threshold discussion in the training-loop conversation) from
        # "something is structurally wrong" (max real-class prob near 1.0
        # but argmax still lands on no-object, which shouldn't be possible
        # unless num_classes/no_object_class bookkeeping is off somewhere).
        real_class_probs = mean_class_logits.softmax(dim=-1)[:, :no_object_class]
        max_real_class_prob = real_class_probs.max().item() if real_class_probs.numel() else float("nan")
        return {
            "scores": scores.new_zeros((0,)),
            "labels": labels.new_zeros((0,), dtype=torch.int64),
            "masks": mask_logits.new_zeros((0, num_frames, *mask_logits.shape[-2:]), dtype=torch.bool),
            "max_real_class_prob": max_real_class_prob,
        }

    kept_scores = scores[keep]
    kept_labels = labels[keep]
    kept_masks = (mask_logits[:, keep].sigmoid() > mask_threshold).permute(1, 0, 2, 3)  # (num_kept, T, H, W)

    order = torch.argsort(kept_scores, descending=True)
    return {
        "scores": kept_scores[order],
        "labels": kept_labels[order],
        "masks": kept_masks[order],
    }
