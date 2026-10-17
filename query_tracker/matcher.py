"""
Hungarian matcher, ported from VidEoMT's VideoHungarianMatcher, converted
from mask-based to box-based matching cost.

Deliberate deviations from the original:

1. No detectron2 dependency (this repo has none, see ytvis_dataloader.py's
   docstring).

2. Per-frame, not per-clip. VidEoMT's matcher operates on a whole clip's
   mask stack (N, T, H, W) in one call. Our tracking scheme (see the
   VidEoMT integration notes in memory) only ever runs Hungarian matching on
   the single frame where a GT track first appears -- every later frame
   reuses that frame's matched query index instead of re-matching. So boxes
   here are (N, 4): one frame, no T axis.

3. No classification cost, even though QueryHead has a class_head (see
   query_head.py's module docstring) -- matching cost is cost_bbox +
   cost_giou only, deciding which query represents which GT track by box
   alignment; the classifier's keep/discard decision is a separate concern
   (see consistent_matcher.py's module docstring).

4. Box cost (cost_bbox=L1, cost_giou=GIoU), standard DETR matching cost --
   replaces the mask-era cost_mask (point-sampled sigmoid BCE) + cost_dice.
   No point sampling: box coordinates are already a compact 4-number
   representation, so there's nothing to subsample the way there was for a
   dense per-pixel mask.
"""

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from query_tracker.config import CONFIG


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """boxes: (..., 4) in (cx, cy, w, h). Returns (..., 4) in (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """boxes1: (N, 4), boxes2: (M, 4), both in (x1, y1, x2, y2). Returns
    (N, M) pairwise GIoU (standard DETR/torchvision definition -- IoU minus
    the fraction of the smallest enclosing box not covered by the union).
    No torchvision dependency (this repo avoids extra deps where a small
    hand-rolled implementation suffices, matching the existing point_sample-
    style precedent in this module's mask-era history)."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # (N, M, 2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # (N, M, 2)
    wh = (rb - lt).clamp(min=0)  # (N, M, 2)
    intersection = wh[:, :, 0] * wh[:, :, 1]  # (N, M)

    union = area1[:, None] + area2[None, :] - intersection
    iou = intersection / union.clamp(min=1e-6)

    enclosing_lt = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    enclosing_rb = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    enclosing_wh = (enclosing_rb - enclosing_lt).clamp(min=0)
    enclosing_area = enclosing_wh[:, :, 0] * enclosing_wh[:, :, 1]

    return iou - (enclosing_area - union) / enclosing_area.clamp(min=1e-6)


def batch_box_cost(pred_boxes: torch.Tensor, tgt_boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """pred_boxes: (N, 4), tgt_boxes: (M, 4), both in (cx, cy, w, h).
    Returns (cost_bbox, cost_giou), each (N, M) -- pairwise L1 distance and
    pairwise (1 - GIoU), the standard DETR matching-cost pair."""
    cost_bbox = torch.cdist(pred_boxes, tgt_boxes, p=1)  # (N, M)
    cost_giou = 1 - generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(tgt_boxes))
    return cost_bbox, cost_giou


class FrameHungarianMatcher(nn.Module):
    """Matches predicted queries to ground-truth instances within a single frame.

    Only called on a GT track's first-appearance frame -- see module
    docstring and the VidEoMT integration notes in memory for why matching
    is not repeated every frame.
    """

    def __init__(
        self,
        cost_bbox: float = CONFIG.matcher.cost_bbox,
        cost_giou: float = CONFIG.matcher.cost_giou,
    ):
        super().__init__()
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        assert cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs: dict, targets: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            outputs: dict with "pred_boxes": (B, num_queries, 4) in
                (cx, cy, w, h), ALREADY sigmoid'd to [0,1] coordinates --
                box_head's raw output is unbounded (see query_head.py), so
                a caller passing raw logits here would silently produce
                wrong matches (comparing unbounded values against [0,1]-
                normalized GT via L1/GIoU cost is meaningless). Not called
                directly anywhere in this codebase today (consistent_
                matcher.py reuses this class only for its cost-weight
                config, reimplementing the actual cost call itself with an
                explicit .sigmoid()) -- documented here for any future
                direct caller.
            targets: list of length B, each a dict with
                "boxes": (num_gts, 4) in (cx, cy, w, h), same convention as
                pred_boxes

        Returns:
            List of length B of (index_i, index_j) int64 tensors: index_i
            selects predicted queries, index_j selects matched targets, with
            len(index_i) == len(index_j) == min(num_queries, num_gts).
        """
        batch_size, num_queries = outputs["pred_boxes"].shape[:2]
        indices = []

        for b in range(batch_size):
            out_box = outputs["pred_boxes"][b]  # (num_queries, 4)
            tgt_box = targets[b]["boxes"].to(out_box)  # (num_gts, 4)

            with torch.autocast("cuda", enabled=False):
                out_box = out_box.float()
                tgt_box = tgt_box.float()
                cost_bbox, cost_giou = batch_box_cost(out_box, tgt_box)

            C = self.cost_bbox * cost_bbox + self.cost_giou * cost_giou
            C = C.reshape(num_queries, -1).cpu()

            indices.append(linear_sum_assignment(C))

        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices
        ]

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Matcher " + self.__class__.__name__
        body = [
            f"cost_bbox: {self.cost_bbox}",
            f"cost_giou: {self.cost_giou}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

