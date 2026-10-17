"""
Clip-level wrapper around FrameHungarianMatcher implementing VidEoMT's
"consistent" matching scheme: a GT track is Hungarian-matched to a query
index only on the frame where it first appears; every later frame reuses
that query index instead of re-matching (see the VidEoMT integration notes
in memory, design doc §7, and VideoHungarianMatcher_Consistent in the
original VidEoMT matcher.py).

Ported with adaptations for this codebase:

1. No `ids` tensor. VidEoMT keys "does this GT track appear in frame f" off
   a per-frame instance-id tensor (-1 sentinel for absent). Our dataloader
   (ytvis_dataloader.py) has no such tensor -- instance presence is instead
   read off the box stack directly: `boxes[gt_idx, f]` equal to the
   ABSENT_BOX_SENTINEL ((-1,-1,-1,-1), see ytvis_dataloader.py) means the
   instance isn't present in frame f. A box has no natural "all-zero =
   absent" convention the way a mask does ((0,0,0,0) is a degenerate but
   valid box), hence the explicit sentinel.

2. Box representation. QueryHead's box_logits are per-query, unbounded
   (cx, cy, w, h, objectness_logit) -- see query_head.py. This matcher
   consumes just the first 4 (cx, cy, w, h) for cost computation;
   objectness_logit plays no role in matching (see point 3 below, same
   reasoning as the mask-era design's mask-only cost).

3. No classification cost, even though QueryHead has a class_head again
   (see query_head.py's module docstring) -- matching cost is still
   cost_bbox + cost_giou only: matching decides WHICH query represents
   WHICH GT track (a box-alignment question), while the classifier's job is
   the separate keep/discard decision at inference and its own supervised
   loss during training (criterion.py's loss_labels) -- there's no reason
   for the classifier's (still-training, not-yet-reliable-early-on) output
   to influence which query gets assigned a track in the first place.
   `targets[b]["labels"]` is accepted for backward API compatibility
   (VideoSetCriterion/callers still pass it) but is UNUSED here.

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
from query_tracker.matcher import FrameHungarianMatcher, batch_box_cost
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL


class ConsistentHungarianMatcher(nn.Module):
    """See module docstring. Wraps a FrameHungarianMatcher (reused for its
    cost computation) with first-appearance-only, query-pinned matching."""

    def __init__(
        self,
        cost_bbox: float = CONFIG.matcher.cost_bbox,
        cost_giou: float = CONFIG.matcher.cost_giou,
    ):
        super().__init__()
        self.frame_matcher = FrameHungarianMatcher(cost_bbox=cost_bbox, cost_giou=cost_giou)

    @staticmethod
    def _first_appearance_frames(boxes: torch.Tensor) -> dict[int, list[int]]:
        """boxes: (num_gts, T, 4). Returns {frame_idx: [gt_idx, ...]} for
        each gt's first frame where it's present (not the
        ABSENT_BOX_SENTINEL), grouped by frame, in the order gts are first
        seen."""
        num_gts, num_frames = boxes.shape[:2]
        frame_to_gts: dict[int, list[int]] = {}
        if num_gts == 0:
            return frame_to_gts

        sentinel = torch.as_tensor(ABSENT_BOX_SENTINEL, dtype=boxes.dtype, device=boxes.device)
        present = (boxes != sentinel).any(dim=-1)  # (num_gts, T)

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
            outputs: dict with "box_logits": (B, T, num_queries, 5) --
                (cx, cy, w, h, objectness_logit) per query
            targets: list of length B (one per clip), each a dict with
                "boxes": (num_gts, T, 4) in (cx, cy, w, h), with
                ABSENT_BOX_SENTINEL marking frames where that instance isn't
                present

        Returns:
            List of length B of (pred_idx, gt_idx) int64 tensors: one
            assignment per clip, covering every GT track matched at its
            first-appearance frame. Query indices already claimed by an
            earlier-appearing track are excluded from later matches.
        """
        box_logits = outputs["box_logits"]

        results = []
        for b in range(box_logits.shape[0]):
            gt_boxes = targets[b]["boxes"]  # (num_gts, T, 4)

            frame_to_gts = self._first_appearance_frames(gt_boxes)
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
                    box_logits[b, f, :, :4].sigmoid(), gt_boxes[used_gt, f], used_query_idx,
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
        frame_pred_boxes: torch.Tensor,
        boxes: torch.Tensor,
        forbidden_query_idx: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same cost computation as FrameHungarianMatcher.forward, but rows
        in `forbidden_query_idx` are excluded from assignment. Needed because
        pinning requires re-solving the LSAP once earlier frames have
        claimed some query slots -- a plain FrameHungarianMatcher call has no
        way to forbid rows.

        frame_pred_boxes MUST already be sigmoid'd to [0,1] coordinates by
        the caller (box_head's raw output is unbounded, see query_head.py --
        comparing raw logits against [0,1]-normalized GT boxes via L1/GIoU
        cost is meaningless and silently produces wrong matches; caught via
        a direct unit test where a deliberately-exact-match query lost to an
        all-zero-logit query whose sigmoid(0)=0.5 happened to be closer to
        GT in RAW logit space than the correct query's own raw (pre-sigmoid)
        values)."""
        num_queries = frame_pred_boxes.shape[0]

        with torch.autocast("cuda", enabled=False):
            out_box = frame_pred_boxes.float()
            tgt_box = boxes.to(out_box)
            cost_bbox, cost_giou = batch_box_cost(out_box, tgt_box)

        C = self.frame_matcher.cost_bbox * cost_bbox + self.frame_matcher.cost_giou * cost_giou
        C = C.reshape(num_queries, -1).cpu()
        if forbidden_query_idx:
            C[forbidden_query_idx, :] = 1e6

        pred_idx, gt_idx = linear_sum_assignment(C.numpy())
        return (
            torch.as_tensor(pred_idx, dtype=torch.int64),
            torch.as_tensor(gt_idx, dtype=torch.int64),
        )

