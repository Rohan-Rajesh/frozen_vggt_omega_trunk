"""
Hungarian matcher, ported from VidEoMT's VideoHungarianMatcher.

Two deliberate deviations from the original:

1. No detectron2 dependency (this repo has none, see ytvis_dataloader.py's
   docstring). `point_sample` is reimplemented directly with
   `F.grid_sample`, which is what detectron2's point_sample does internally:
   normalized [0,1] point coords -> [-1,1] grid-sample coords, sampled with
   align_corners=False.

2. Per-frame, not per-clip. VidEoMT's matcher operates on a whole clip's
   mask stack (N, T, H, W) in one call. Our tracking scheme (see the
   VidEoMT integration notes in memory) only ever runs Hungarian matching on
   the single frame where a GT track first appears -- every later frame
   reuses that frame's matched query index instead of re-matching. So masks
   here are (N, H, W): one frame, no T axis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from query_tracker.config import CONFIG


def point_sample(inputs: torch.Tensor, point_coords: torch.Tensor, align_corners: bool = False) -> torch.Tensor:
    """inputs: (N, C, H, W). point_coords: (N, P, 2) in [0, 1]. Returns (N, C, P)."""
    grid = 2.0 * point_coords - 1.0
    grid = grid.unsqueeze(2)  # (N, P, 1, 2), grid_sample expects (N, H_out, W_out, 2)
    sampled = F.grid_sample(inputs, grid, align_corners=align_corners)  # (N, C, P, 1)
    return sampled.squeeze(3)


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """inputs, targets: (N, P) and (M, P). Returns (N, M) pairwise dice cost."""
    inputs = inputs.sigmoid()
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """inputs, targets: (N, P) and (M, P). Returns (N, M) pairwise BCE cost."""
    hw = inputs.shape[1]
    pos = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
    neg = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction="none")
    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum("nc,mc->nm", neg, (1 - targets))
    return loss / hw


class FrameHungarianMatcher(nn.Module):
    """Matches predicted queries to ground-truth instances within a single frame.

    Only called on a GT track's first-appearance frame -- see module
    docstring and the VidEoMT integration notes in memory for why matching
    is not repeated every frame.
    """

    def __init__(
        self,
        cost_class: float = CONFIG.matcher.cost_class,
        cost_mask: float = CONFIG.matcher.cost_mask,
        cost_dice: float = CONFIG.matcher.cost_dice,
        num_points: int = CONFIG.matcher.num_points,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "all costs cant be 0"
        self.num_points = num_points

    @torch.no_grad()
    def forward(self, outputs: dict, targets: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            outputs: dict with
                "pred_logits": (B, num_queries, num_classes)
                "pred_masks":  (B, num_queries, H, W)
            targets: list of length B, each a dict with
                "labels": (num_gts,) int64 class labels
                "masks":  (num_gts, H, W) float/bool masks, same (H, W) as pred_masks

        Returns:
            List of length B of (index_i, index_j) int64 tensors: index_i
            selects predicted queries, index_j selects matched targets, with
            len(index_i) == len(index_j) == min(num_queries, num_gts).
        """
        batch_size, num_queries = outputs["pred_logits"].shape[:2]
        indices = []

        for b in range(batch_size):
            out_prob = outputs["pred_logits"][b].softmax(-1)  # (num_queries, num_classes)
            tgt_ids = targets[b]["labels"].to(torch.int64)

            valid_mask = (tgt_ids >= 0) & (tgt_ids < out_prob.shape[-1])
            safe_tgt_ids = tgt_ids.clone()
            safe_tgt_ids[~valid_mask] = 0

            cost_class = -out_prob[:, safe_tgt_ids]
            if (~valid_mask).any():
                cost_class[:, ~valid_mask] = 0.0

            out_mask = outputs["pred_masks"][b]  # (num_queries, H, W)
            tgt_mask = targets[b]["masks"].to(out_mask)  # (num_gts, H, W)

            out_mask = out_mask.unsqueeze(1)  # (num_queries, 1, H, W)
            tgt_mask = tgt_mask.unsqueeze(1)  # (num_gts, 1, H, W)

            point_coords = torch.rand(1, self.num_points, 2, device=out_mask.device)
            tgt_mask = point_sample(
                tgt_mask, point_coords.repeat(tgt_mask.shape[0], 1, 1).to(tgt_mask), align_corners=False
            ).flatten(1)
            out_mask = point_sample(
                out_mask, point_coords.repeat(out_mask.shape[0], 1, 1).to(out_mask), align_corners=False
            ).flatten(1)

            with torch.autocast("cuda", enabled=False):
                out_mask = out_mask.float()
                tgt_mask = tgt_mask.float()
                cost_mask = batch_sigmoid_ce_loss(out_mask, tgt_mask)
                cost_dice = batch_dice_loss(out_mask, tgt_mask)

            C = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice
            C = C.reshape(num_queries, -1).cpu()

            indices.append(linear_sum_assignment(C))

        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices
        ]

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Matcher " + self.__class__.__name__
        body = [
            f"cost_class: {self.cost_class}",
            f"cost_mask: {self.cost_mask}",
            f"cost_dice: {self.cost_dice}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
