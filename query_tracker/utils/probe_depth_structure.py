"""
Do 3D-STRUCTURAL features from VGGT's depth map predict the judge's
verdict? A cheap probe before committing to a full cache rebuild.

WHY THIS, AND WHY NOW
---------------------------------------------------------------------
Everything measured so far says the verdict is hard to predict from what
the head currently sees:

    8 geometric (2D box trajectory)        -> 0.674 val AUROC
    + 8 appearance                         -> ~0.67
    + 4 depth-CONFIDENCE                   -> 0.679
    pipeline's own 15 pre-recon fields     -> 0.592 (combined)

But the judge's stated reasons are about 3D STRUCTURE -- "the geometry
appears collapsed and blob-like", "legs appearing fused or misaligned",
"collapsed and shapeless in multiple views". Those have plausible 3D
antecedents that NONE of the above features can express:

  * A "flat"/"collapsed" object may show a near-degenerate depth
    distribution inside its box -- little depth variation, i.e. no real
    3D extent to reconstruct.
  * Geometry incoherent "across views" may show as depth statistics that
    disagree between frames after accounting for the object's scale.

The existing cache uses DenseHead's depth_conf and DISCARDS the depth map
(build_track_cache.py: `_depth, depth_conf = dense_head(...)`). So actual
3D structure has never been tested -- the 0.592 bound does not cover it,
because the pipeline does not log these quantities either.

This probe computes depth-structure features on a SUBSET of videos and
reports each one's univariate AUROC against the accept/reject label.

DECISION RULE
  * Some feature >= 0.65 alone
        3D structure carries signal the current features miss. Worth
        adding to the cache properly and retraining.
  * Everything 0.50-0.60
        3D structure is no better than what we have. The verdict depends
        on the mesh generator's own behaviour rather than on observable
        input, and stopping is justified.

Univariate AUROC on a per-FRAME-aggregated feature is a weaker test than
the real head (which aggregates 64 frames with a transformer), so treat a
0.60 here as more promising than it looks and a 0.52 as fairly damning.

Usage:
    python -m query_tracker.utils.probe_depth_structure \
        --root-path /gscratch/scrubbed/rohanr12/nymeria_blender/train \
        --vggt-checkpoint-path .../vggt_omega_1b_512.pt \
        --query-tracker-checkpoint .../query_tracker_step10000.pt \
        --limit-videos 150
"""

import argparse
import json
import os

import numpy as np
import torch

from query_tracker.config import CONFIG
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from vggt_omega.models.heads import DenseHead
from vggt_omega.utils.load_fn import load_and_preprocess_images
from query_tracker.track_class_head import subsample_frame_indices
from query_tracker.utils.build_track_cache import (
    label_tracks, track_gt_iou_matrix,
)
from query_tracker.utils.visualize import _load_gt_boxes, _run_windowed_inference
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens

FEATURE_NAMES = [
    "depth_range",          # p90 - p10 inside the box: 3D extent
    "depth_std",            # spread of depth: "flat" objects are small here
    "depth_rel_range",      # range / median depth: scale-invariant extent
    "depth_grad_mean",      # mean |gradient|: surface detail vs blob
    "depth_bimodality",     # |mean - median| / std: object-vs-background split
    "depth_fg_frac",        # fraction nearer than box median: how much is object
    "xview_depth_var",      # VARIANCE ACROSS FRAMES of rel_range (incoherence)
    "xview_std_var",        # variance across frames of normalized std
]


def depth_structure_features(depth, boxes_cxcywh, present):
    """(T,H,W) depth + (T,N,4) boxes -> (N, 8) per-TRACK features.

    Per-frame quantities are averaged over present frames; the two
    'xview_' features are instead the VARIANCE across frames, which is
    where cross-view incoherence would appear.
    """
    num_frames, num_tracks = present.shape
    height, width = depth.shape[-2:]
    per_frame = np.full((num_frames, num_tracks, 6), np.nan, dtype=np.float64)

    for t in range(num_frames):
        if not present[t].any():
            continue
        d_t = depth[t]
        if d_t.ndim == 3:            # (H, W, 1) -> (H, W)
            d_t = d_t.squeeze(-1)
        for n in torch.nonzero(present[t], as_tuple=True)[0].tolist():
            cx, cy, w, h = boxes_cxcywh[t, n].tolist()
            x1 = max(0, min(width, int(round((cx - w / 2) * width))))
            x2 = max(0, min(width, int(round((cx + w / 2) * width))))
            y1 = max(0, min(height, int(round((cy - h / 2) * height))))
            y2 = max(0, min(height, int(round((cy + h / 2) * height))))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            crop = d_t[y1:y2, x1:x2].float()
            if crop.numel() < 8 or not torch.isfinite(crop).all():
                continue
            flat = crop.flatten()
            p10 = torch.quantile(flat, 0.10).item()
            p90 = torch.quantile(flat, 0.90).item()
            med = torch.quantile(flat, 0.50).item()
            std = flat.std().item()
            rng = p90 - p10
            # Scale-invariant: a distant object has smaller absolute depth
            # range purely from being far away, which would otherwise
            # correlate with box size rather than with 3D structure.
            denom = abs(med) + 1e-6
            gy = (crop[1:, :] - crop[:-1, :]).abs().mean().item() if crop.shape[0] > 1 else 0.0
            gx = (crop[:, 1:] - crop[:, :-1]).abs().mean().item() if crop.shape[1] > 1 else 0.0
            per_frame[t, n] = (
                rng,
                std,
                rng / denom,
                (gx + gy) / 2.0 / denom,
                abs(flat.mean().item() - med) / (std + 1e-6),
                float((flat < med).float().mean().item()),
            )

    out = np.zeros((num_tracks, len(FEATURE_NAMES)), dtype=np.float64)
    for n in range(num_tracks):
        col = per_frame[:, n, :]
        ok = ~np.isnan(col[:, 0])
        if ok.sum() == 0:
            continue
        out[n, :6] = np.nanmean(col[ok], axis=0)
        # Cross-view incoherence: how much the scale-invariant extent and
        # spread DISAGREE between frames of the same track.
        out[n, 6] = np.nanvar(col[ok, 2]) if ok.sum() > 1 else 0.0
        out[n, 7] = np.nanvar(col[ok, 1] / (np.abs(col[ok, 0]) + 1e-6)) if ok.sum() > 1 else 0.0
    return out


def auroc(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    ok = np.isfinite(scores)
    scores, labels = scores[ok], labels[ok]
    pos, neg = int((labels == 1).sum()), int((labels == 0).sum())
    if pos == 0 or neg == 0:
        return float("nan"), 0
    # Ties MUST get averaged ranks. With plain argsort, a constant feature
    # (e.g. depth_range when every box is degenerate) is ordered by array
    # index, and scores 1.0 whenever the positives happen to sit later --
    # turning a feature that carries no information at all into an
    # apparent perfect predictor.
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg)), len(scores)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root-path", required=True)
    p.add_argument("--vggt-checkpoint-path", required=True)
    p.add_argument("--query-tracker-checkpoint", required=True)
    p.add_argument("--limit-videos", type=int, default=150,
                   help="A probe, not a cache build: 150 videos gives ~300 "
                        "tracks, enough to separate 0.52 from 0.65.")
    p.add_argument("--max-frames", type=int, default=CONFIG.model.track_class_max_frames)
    p.add_argument("--match-iou", type=float, default=0.3)
    p.add_argument("--window-size", type=int, default=CONFIG.data.num_frames)
    p.add_argument("--window-overlap", type=int, default=2)
    p.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    p.add_argument("--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold)
    p.add_argument("--min-box-area", type=float, default=CONFIG.eval.min_box_area)
    p.add_argument("--track-match-iou", type=float, default=0.3)
    p.add_argument("--query-slot-bonus", type=float, default=0.2)
    p.add_argument("--query-slot-min-iou", type=float, default=0.05)
    p.add_argument("--min-track-windows", type=int, default=2)
    p.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    p.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    p.add_argument("--device", default=CONFIG.eval.device)
    args = p.parse_args()
    nms = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    with open(os.path.join(args.root_path, "annotations.json")) as f:
        data = json.load(f)
    anns_by_video = {}
    for ann in data["annotations"]:
        anns_by_video.setdefault(ann["video_id"], []).append(ann)
    videos = data["videos"][: args.limit_videos]

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path,
                         patch_size=CONFIG.model.patch_size).to(device)
    load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()

    from query_tracker.query_tracker import _load_prefixed_weights
    dense_head = DenseHead(dim_in=2 * CONFIG.model.embed_dim,
                           patch_size=CONFIG.model.patch_size).to(device)
    _load_prefixed_weights(dense_head, args.vggt_checkpoint_path, "dense_head.")
    dense_head.eval()

    frames_root = os.path.join(args.root_path, "frames")
    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    all_feats, all_labels = [], []
    for vi, v in enumerate(videos):
        try:
            paths = [os.path.join(frames_root, n) for n in v["file_names"]]
            images = load_and_preprocess_images(
                paths, mode=args.resize_mode,
                image_resolution=args.image_resolution,
                patch_size=CONFIG.model.patch_size,
            ).to(device)
            track_boxes, _scores, track_frame_scores = _run_windowed_inference(
                model, images,
                images.shape[-2] // CONFIG.model.patch_size,
                images.shape[-1] // CONFIG.model.patch_size,
                window_size=args.window_size, window_overlap=args.window_overlap,
                keep_threshold=args.keep_threshold, nms_iou_threshold=nms,
                min_box_area=args.min_box_area, track_class_threshold=None,
                track_match_iou=args.track_match_iou,
                query_slot_bonus=args.query_slot_bonus,
                query_slot_min_iou=args.query_slot_min_iou,
                min_track_windows=args.min_track_windows,
            )
        except Exception as e:                      # one bad video must not end the probe
            print(f"[{vi+1}/{len(videos)}] video_{v['id']}: SKIP ({type(e).__name__}: {e})")
            continue

        num_tracks = track_boxes.shape[1]
        if num_tracks == 0:
            continue
        video_anns = anns_by_video.get(v["id"], [])
        gt_np = _load_gt_boxes(v, video_anns)
        gt_labels = np.array([1 if a.get("category_id", 1) == 1 else 0
                              for a in video_anns], dtype=np.int64)
        if gt_np.shape[0] and gt_np.shape[1] == track_boxes.shape[0]:
            iou_m = track_gt_iou_matrix(track_boxes, torch.from_numpy(gt_np).to(device), sentinel)
        else:
            continue
        labels, _ious, _mg = label_tracks(iou_m, gt_labels, args.match_iou)

        idx = torch.as_tensor(
            subsample_frame_indices(track_boxes.shape[0], args.max_frames),
            dtype=torch.long, device=device)
        boxes_sub = track_boxes[idx]
        present = (boxes_sub != sentinel.to(boxes_sub)).any(dim=-1)

        sub_images = images[idx]
        _pt, agg_list, pts = frames_to_patch_tokens(
            model.aggregator, sub_images, return_aggregator_outputs=True)
        with torch.autocast(device_type="cuda", enabled=False):
            depth, _conf = dense_head(agg_list, images=sub_images.unsqueeze(0),
                                      patch_token_start=pts)

        feats = depth_structure_features(depth[0].cpu(), boxes_sub.clamp(0, 1).cpu(),
                                         present.cpu())
        for n in range(num_tracks):
            if labels[n] >= 0:
                all_feats.append(feats[n])
                all_labels.append(int(labels[n]))

        if (vi + 1) % 20 == 0:
            print(f"[{vi+1}/{len(videos)}] {len(all_labels)} labelled tracks so far",
                  flush=True)

    if len(all_labels) < 30:
        raise SystemExit(f"Only {len(all_labels)} labelled tracks -- raise --limit-videos.")

    X = np.stack(all_feats)
    y = np.array(all_labels)
    print(f"\n{len(y)} labelled tracks ({y.mean():.1%} accepted)\n")
    print(f"{'AUROC':>7}  {'|dist|':>7}  {'n':>6}  feature")
    print("-" * 56)
    scored = []
    for j, name in enumerate(FEATURE_NAMES):
        a, n = auroc(X[:, j], y)
        if not np.isnan(a):
            scored.append((max(a, 1 - a), a, n, name))
    for strength, a, n, name in sorted(scored, reverse=True):
        print(f"{a:>7.3f}  {strength:>7.3f}  {n:>6}  {name}")

    best = max((s for s, _, _, _ in scored), default=0.5)
    print()
    if best >= 0.65:
        print(f"Best single feature reaches {best:.3f}. 3D structure carries signal")
        print("the current 20-dim feature set does not. Worth adding to the cache")
        print("and retraining -- a transformer over 64 frames should beat this")
        print("univariate number.")
    elif best >= 0.60:
        print(f"Best is {best:.3f} -- marginal. Univariate on frame-averaged values")
        print("understates what the head could do, so this is not a clear no, but")
        print("the gain over 0.679 would likely be small.")
    else:
        print(f"Best single feature is only {best:.3f}. Depth structure is no more")
        print("predictive than what the head already sees. Combined with the")
        print("pipeline's own 0.592 bound and the judge's mesh-artifact reasons,")
        print("this supports stopping: the verdict depends on the mesh generator's")
        print("behaviour rather than on observable input.")


if __name__ == "__main__":
    main()

