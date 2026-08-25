"""
Standalone diagnostic: dumps RAW sigmoid(mask_logits) probability heatmaps
for kept tracks -- BEFORE mask_threshold binarization and BEFORE
min_component_pixels connected-component cleanup -- to distinguish two
hypotheses for the scattered/fragmented crops seen in extract_objects.py's
output:

  1. Postprocessing artifact: the raw prediction has ONE coherent
     high-probability peak region, and thresholding/cleanup is somehow
     fragmenting it (or letting noise survive alongside it).
  2. Genuine mask-branch incoherence: the raw prediction ITSELF is
     multi-modal/scattered, with several separated high-probability regions
     -- no amount of postprocessing can fix this, since there's no single
     coherent blob to recover.

Also confirmed a real bug in visualize.py's _refine_selected_masks while
building this: it keeps EVERY connected component above min_component_pixels,
not just the largest -- so if a query's raw prediction genuinely has several
separately-large-enough peaks, ALL of them survive cleanup. That alone could
explain multiple SEPARATED blobs surviving (hypothesis 1's mild form), but
not the number/scatter seen in practice -- this script's heatmaps settle it
directly either way.

Usage:
    python -m query_tracker.utils.dump_raw_masks \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./raw_mask_viz \
        --num-videos 2

Writes, per video, per kept track, per frame:
    <output-dir>/video_<video_id>/track_<i>/frame_<t>_heatmap.png
a grayscale heatmap of sigmoid(mask_logits) for that query/frame, upsampled
(bilinear, same as _refine_selected_masks) to the frame's resolution but
with NO thresholding and NO component cleanup -- raw confidence only, plus
a second copy with the frame's own mask_threshold contour overlaid in red
so you can see exactly what postprocessing would keep.

Shares windowed-inference machinery with visualize.py -- see that module's
docstring for the windowing/tracking rationale. This script only skips the
final binarize+cleanup step to expose what's underneath it.
"""

import argparse
import json
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image

from query_tracker.config import CONFIG
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.utils.visualize import _flow_smooth_track_logits, _run_windowed_inference
from vggt_omega.utils.load_fn import load_and_preprocess_images


def _heatmap_image(prob: np.ndarray) -> Image.Image:
    """prob: (H, W) float in [0, 1]. Returns a grayscale PIL Image (0=black/
    p=0, 255=white/p=1) -- raw confidence, no threshold applied."""
    return Image.fromarray((prob * 255).astype(np.uint8), mode="L")


def _heatmap_with_threshold_contour(prob: np.ndarray, mask_threshold: float) -> Image.Image:
    """Same grayscale heatmap, with the mask_threshold contour (what
    postprocessing would actually keep, pre-component-cleanup) drawn in red
    -- so a peak that's real but just under threshold, vs. a peak that
    clears threshold, are both visible in one image."""
    gray = (prob * 255).astype(np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    above_threshold = (prob > mask_threshold).astype(np.uint8)
    contours, _ = cv2.findContours(above_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (255, 0, 0), thickness=1)
    return Image.fromarray(rgb, mode="RGB")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-root-path", required=True)
    parser.add_argument("--vggt-checkpoint-path", required=True)
    parser.add_argument("--query-tracker-checkpoint", required=True)
    parser.add_argument("--output-dir", default="./raw_mask_viz")
    parser.add_argument("--num-videos", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for video selection.")
    parser.add_argument(
        "--max-frames-per-track", type=int, default=5,
        help="Only dump heatmaps for up to this many frames per track (evenly spaced across "
             "the track's observed frames), to keep output size manageable.",
    )
    parser.add_argument("--window-size", type=int, default=CONFIG.data.num_frames)
    parser.add_argument("--window-overlap", type=int, default=2)
    parser.add_argument("--track-match-iou", type=float, default=0.3)
    parser.add_argument("--query-slot-bonus", type=float, default=0.2)
    parser.add_argument("--query-slot-min-iou", type=float, default=0.05)
    parser.add_argument("--min-track-windows", type=int, default=2)
    parser.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    parser.add_argument("--mask-threshold", type=float, default=CONFIG.eval.mask_threshold)
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Same as visualize.py's flag of the same name -- pass a negative value to disable NMS.",
    )
    parser.add_argument("--min-area-pixels", type=int, default=CONFIG.eval.min_area_pixels)
    parser.add_argument(
        "--temporal-current-weight", type=float, default=0.7,
        help="Same as visualize.py's flag of the same name. 1.0 disables optical-flow smoothing.",
    )
    parser.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    parser.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    parser.add_argument("--device", default=CONFIG.eval.device)
    args = parser.parse_args()
    nms_iou_threshold = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    with open(os.path.join(args.test_root_path, "annotations.json")) as f:
        gt_data = json.load(f)
    videos = gt_data["videos"]

    rng = random.Random(args.seed)
    picked = rng.sample(videos, k=min(args.num_videos, len(videos)))

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path, patch_size=CONFIG.model.patch_size).to(device)
    state = load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()
    print(f"Loaded checkpoint from step {state.get('step', '?')}")

    os.makedirs(args.output_dir, exist_ok=True)
    frames_root = os.path.join(args.test_root_path, "frames")

    for video in picked:
        video_id = video["id"]
        frame_paths = [os.path.join(frames_root, name) for name in video["file_names"]]
        print(f"video_id={video_id}: {len(frame_paths)} real frame(s)")

        images = load_and_preprocess_images(
            frame_paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)  # (T, 3, target_h, target_w)
        target_h, target_w = images.shape[-2], images.shape[-1]
        patch_h, patch_w = target_h // CONFIG.model.patch_size, target_w // CONFIG.model.patch_size

        mask_logits, track_scores = _run_windowed_inference(
            model,
            images,
            patch_h,
            patch_w,
            window_size=args.window_size,
            window_overlap=args.window_overlap,
            mask_threshold=args.mask_threshold,
            keep_threshold=args.keep_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_area_pixels=args.min_area_pixels,
            track_match_iou=args.track_match_iou,
            query_slot_bonus=args.query_slot_bonus,
            query_slot_min_iou=args.query_slot_min_iou,
            min_track_windows=args.min_track_windows,
        )
        mask_logits = _flow_smooth_track_logits(
            mask_logits, images, current_frame_weight=args.temporal_current_weight,
        )  # (T, num_tracks, H_mask, W_mask)
        num_kept = track_scores.numel()
        scores = track_scores.tolist()
        print(f"  {num_kept} kept track(s), scores={[f'{s:.3f}' for s in scores]}")

        video_dir = os.path.join(args.output_dir, f"video_{video_id}")
        num_frames = mask_logits.shape[0]
        for track_idx in range(num_kept):
            # -20.0 is _run_windowed_inference's missing-track sentinel logit.
            observed_frames = [
                t for t in range(num_frames) if float(mask_logits[t, track_idx].max()) > -19.0
            ]
            if not observed_frames:
                continue
            if len(observed_frames) > args.max_frames_per_track:
                idx = np.linspace(0, len(observed_frames) - 1, args.max_frames_per_track).round().astype(int)
                observed_frames = [observed_frames[i] for i in sorted(set(idx.tolist()))]

            track_dir = os.path.join(video_dir, f"track_{track_idx}")
            os.makedirs(track_dir, exist_ok=True)
            for t in observed_frames:
                logits_t = mask_logits[t, track_idx].unsqueeze(0).unsqueeze(0)  # (1, 1, H_mask, W_mask)
                prob = torch.nn.functional.interpolate(
                    logits_t, size=(target_h, target_w), mode="bilinear", align_corners=False,
                ).sigmoid()[0, 0].cpu().numpy()

                _heatmap_image(prob).save(os.path.join(track_dir, f"frame_{t}_heatmap.png"))
                _heatmap_with_threshold_contour(prob, args.mask_threshold).save(
                    os.path.join(track_dir, f"frame_{t}_heatmap_contour.png")
                )
            print(f"  track_{track_idx} (score={scores[track_idx]:.3f}): dumped {len(observed_frames)} heatmap(s) to {track_dir}/")

    print("\nDone.")


if __name__ == "__main__":
    main()

