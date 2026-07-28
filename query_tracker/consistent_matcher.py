"""
Clip-level wrapper around FrameHungarianMatcher implementing VidEoMT's
"consistent" matching scheme: a GT track is Hungarian-matched to a query
index only on the frame where it first appears; every later frame reuses
that query index instead of re-matching (see the VidEoMT integration notes
in memory, design doc §7, and VideoHungarianMatcher_Consistent in the
original VidEoMT matcher.py).

Ported with two adaptations for this codebase:

1. No `ids` tensor. VidEoMT keys "does this GT track appear in frame f" off
   a per-frame instance-id tensor (-1 sentinel for absent). Our dataloader
   (ytvis_dataloader.py) has no such tensor -- instance presence is instead
   read directly off the mask stack (`masks[gt_idx, f].any()`), which is
   equivalent for our data (an absent instance's mask is all-zero, see
   YTVISDataset.__getitem__).

2. Mask resolution. QueryHead's mask_logits are at the aggregator's
   patch-grid resolution x4 (two 2x ScaleBlock upscale stages), not full
   image resolution. This matcher assumes `targets[b]["masks"]` is ALREADY
   at mask_logits' (H, W) -- downsampling from the dataloader's full-res
   masks is the caller's responsibility (VideoSetCriterion.forward does this
   once, then passes the same downsampled targets to both the matcher and
   the loss functions, so there's a single source of truth for the resize
   rather than two call sites that could drift out of sync).

Output convention deliberately differs from VidEoMT's: VidEoMT's matcher
returns one (pred_idx, gt_idx) pair per flattened (B*T) frame, with the same
clip-level assignment duplicated T times, because their loss loop consumes a
flattened B*T batch. This matcher indexes (B, T, ...) directly (no
flattening) and returns exactly one (pred_idx, gt_idx) pair per clip -- no
duplication -- for a per-clip loss loop to consume directly.

QueryTracker calls this with B=1 today (frames_to_patch_tokens/QueryHead
both operate on one video at a time; QueryTracker.forward loops over a
dataloader batch in Python rather than passing multiple videos through the
aggregator/query head as a real batch dimension), so the `for b in
range(batch_size)` loop below runs once in practice. It's written
batch-general rather than hardcoded to B=1 so it keeps working unchanged if
QueryTracker is later changed to batch multiple videos per forward call --
but that's not exercised today.
"""

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from query_tracker.config import CONFIG
from query_tracker.matcher import FrameHungarianMatcher, batch_dice_loss, batch_sigmoid_ce_loss, point_sample


class ConsistentHungarianMatcher(nn.Module):
    """See module docstring. Wraps a FrameHungarianMatcher (reused for its
    cost computation) with first-appearance-only, query-pinned matching."""

    def __init__(
        self,
        cost_class: float = CONFIG.matcher.cost_class,
        cost_mask: float = CONFIG.matcher.cost_mask,
        cost_dice: float = CONFIG.matcher.cost_dice,
        num_points: int = CONFIG.matcher.num_points,
    ):
        super().__init__()
        self.frame_matcher = FrameHungarianMatcher(
            cost_class=cost_class, cost_mask=cost_mask, cost_dice=cost_dice, num_points=num_points
        )

    @staticmethod
    def _first_appearance_frames(masks: torch.Tensor) -> dict[int, list[int]]:
        """masks: (num_gts, T, H, W). Returns {frame_idx: [gt_idx, ...]} for
        each gt's first frame with a non-empty mask, grouped by frame,
        in the order gts are first seen."""
        num_gts, num_frames = masks.shape[:2]
        frame_to_gts: dict[int, list[int]] = {}
        if num_gts == 0:
            return frame_to_gts

        present = masks.reshape(num_gts, num_frames, -1).any(dim=-1)  # (num_gts, T)

        for gt_idx in range(num_gts):
            appears_at = torch.nonzero(present[gt_idx], as_tuple=True)[0]
            if appears_at.numel() == 0:
                continue  # never appears in this clip -- nothing to match
            first_frame = appears_at[0].item()
            frame_to_gts.setdefault(first_frame, []).append(gt_idx)
        return frame_to_gts

    @torch.no_grad()
    def forward(self, outputs: dict, targets: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            outputs: dict with
                "class_logits": (B, T, num_queries, num_classes)
                "mask_logits":  (B, T, num_queries, H, W)
            targets: list of length B (one per clip), each a dict with
                "labels": (num_gts,) int64 class labels
                "masks":  (num_gts, T, H, W) float/bool masks, ALREADY at
                          mask_logits' (H, W) resolution (see module
                          docstring -- downsampling is the caller's job)

        Returns:
            List of length B of (pred_idx, gt_idx) int64 tensors: one
            assignment per clip, covering every GT track matched at its
            first-appearance frame. Query indices already claimed by an
            earlier-appearing track are excluded from later matches.
        """
        class_logits = outputs["class_logits"]
        mask_logits = outputs["mask_logits"]

        results = []
        for b in range(class_logits.shape[0]):
            gt_masks = targets[b]["masks"]  # (num_gts, T, H, W)
            gt_labels = targets[b]["labels"]  # (num_gts,)

            frame_to_gts = self._first_appearance_frames(gt_masks)
            need_match_frames = sorted(frame_to_gts.keys())

            used_query_idx: list[int] = []
            matched_pred: list[int] = []
            matched_gt: list[int] = []

            for f in need_match_frames:
                used_gt = frame_to_gts[f]

                # FrameHungarianMatcher has no notion of "forbidden rows", so
                # frames after the first use _match_excluding to re-solve the
                # LSAP with already-claimed query indices blocked out. On the
                # first frame (used_query_idx empty) this is a no-op and the
                # result is identical to a plain FrameHungarianMatcher call.
                pred_idx, gt_idx = self._match_excluding(
                    class_logits[b, f], mask_logits[b, f],
                    gt_labels[used_gt], gt_masks[used_gt, f],
                    used_query_idx,
                )

                used_query_idx.extend(pred_idx.tolist())
                matched_pred.extend(pred_idx.tolist())
                matched_gt.extend(int(used_gt[i]) for i in gt_idx.tolist())

            results.append((
                torch.as_tensor(matched_pred, dtype=torch.int64),
                torch.as_tensor(matched_gt, dtype=torch.int64),
            ))

        return results

    def _match_excluding(
        self,
        frame_class_logits: torch.Tensor,
        frame_mask_logits: torch.Tensor,
        labels: torch.Tensor,
        masks: torch.Tensor,
        forbidden_query_idx: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same cost computation as FrameHungarianMatcher.forward, but rows
        in `forbidden_query_idx` are excluded from assignment. Needed because
        pinning requires re-solving the LSAP once earlier frames have
        claimed some query slots -- a plain FrameHungarianMatcher call has no
        way to forbid rows."""
        num_queries, num_classes = frame_class_logits.shape
        out_prob = frame_class_logits.softmax(-1)
        tgt_ids = labels.to(torch.int64)

        valid_mask = (tgt_ids >= 0) & (tgt_ids < num_classes)
        safe_tgt_ids = tgt_ids.clone()
        safe_tgt_ids[~valid_mask] = 0
        cost_class = -out_prob[:, safe_tgt_ids]
        if (~valid_mask).any():
            cost_class[:, ~valid_mask] = 0.0

        out_mask = frame_mask_logits.unsqueeze(1)  # (num_queries, 1, H, W)
        tgt_mask = masks.to(out_mask).unsqueeze(1)  # (num_gts, 1, H, W)

        point_coords = torch.rand(1, self.frame_matcher.num_points, 2, device=out_mask.device)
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

        C = (
            self.frame_matcher.cost_mask * cost_mask
            + self.frame_matcher.cost_class * cost_class
            + self.frame_matcher.cost_dice * cost_dice
        )
        C = C.reshape(num_queries, -1).cpu()
        if forbidden_query_idx:
            C[forbidden_query_idx, :] = 1e6

        pred_idx, gt_idx = linear_sum_assignment(C.numpy())
        return (
            torch.as_tensor(pred_idx, dtype=torch.int64),
            torch.as_tensor(gt_idx, dtype=torch.int64),
        )
