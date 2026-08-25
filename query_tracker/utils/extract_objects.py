"""
Standalone extraction script: runs the same windowed-inference pipeline as
visualize.py, then for every kept track writes ISOLATED per-frame object
crops -- background masked out (RGBA, transparent outside the mask),
cropped to the mask's bounding box with padding -- as input for a
downstream multi-view reconstruction model (e.g. MV-SAM3D) that expects one
image per object per view, not full frames with an overlay.

Usage:
    python -m query_tracker.utils.extract_objects \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./extracted_objects \
        --num-videos 4 [--bbox-padding 0.1] [--min-mask-pixels 1]

Writes, per video, per kept track:
    <output-dir>/video_<video_id>/track_<i>/frame_<t>.png
one RGBA PNG per frame the track has a non-empty mask in (frames where the
track wasn't detected are skipped entirely, not written as blank/empty
crops), cropped to that frame's mask bounding box expanded by
--bbox-padding (fraction of the box's own width/height) and clipped to the
frame's bounds, with every pixel outside the (uncropped) mask set to
alpha=0.

Shares ALL inference/postprocessing machinery with visualize.py (windowed
inference across trained-length windows with reset+reassociate tracking,
bilinear mask upsampling + small-component cleanup, optional optical-flow
temporal smoothing) -- see that module's docstring for the full rationale.
This script only adds the final crop-and-isolate step; it does not
duplicate any inference logic.
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from query_tracker.config import CONFIG
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.utils.visualize import (
    _flow_smooth_track_logits,
    _refine_selected_masks,
    _run_windowed_inference,
)
from vggt_omega.utils.load_fn import load_and_preprocess_images


def _mask_bbox_with_padding(
    mask: np.ndarray, padding_fraction: float, image_h: int, image_w: int,
) -> tuple[int, int, int, int] | None:
    """mask: (H, W) bool. Returns (left, top, right, bottom) -- the mask's
    tight bounding box expanded by `padding_fraction` of its own
    width/height on each side, clipped to [0, image_w) x [0, image_h). None
    if the mask is empty."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1

    pad_y = int(round((bottom - top) * padding_fraction))
    pad_x = int(round((right - left) * padding_fraction))
    top = max(top - pad_y, 0)
    bottom = min(bottom + pad_y, image_h)
    left = max(left - pad_x, 0)
    right = min(right + pad_x, image_w)
    return left, top, right, bottom


def _isolated_object_crop(
    frame_chw: torch.Tensor, mask: np.ndarray, padding_fraction: float,
) -> Image.Image | None:
    """frame_chw: (3, H, W) float in [0, 1]. mask: (H, W) bool, same
    resolution as the frame. Returns an RGBA PIL Image cropped to the
    mask's padded bounding box with alpha=0 outside the (uncropped) mask,
    or None if the mask is empty."""
    image_h, image_w = mask.shape
    bbox = _mask_bbox_with_padding(mask, padding_fraction, image_h, image_w)
    if bbox is None:
        return None
    left, top, right, bottom = bbox

    frame_uint8 = (frame_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    alpha = (mask.astype(np.uint8) * 255)
    rgba = np.dstack([frame_uint8, alpha])  # (H, W, 4)
    cropped = rgba[top:bottom, left:right]
    return Image.fromarray(cropped, mode="RGBA")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-root-path", required=True)
    parser.add_argument("--vggt-checkpoint-path", required=True)
    parser.add_argument("--query-tracker-checkpoint", required=True)
    parser.add_argument("--output-dir", default="./extracted_objects")
    parser.add_argument("--num-videos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for video selection.")
    parser.add_argument(
        "--bbox-padding", type=float, default=0.1,
        help="Padding around each frame's mask bounding box, as a fraction of the box's own "
             "width/height (0.1 default = 10%% margin on each side, clipped to the frame).",
    )
    parser.add_argument(
        "--min-mask-pixels", type=int, default=1,
        help="Skip writing a frame's crop if that track's mask has fewer than this many "
             "foreground pixels in that frame (1 = only skip genuinely empty frames).",
    )
    parser.add_argument(
        "--window-size", type=int, default=CONFIG.data.num_frames,
        help="Same as visualize.py's flag of the same name.",
    )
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
        "--min-component-pixels", type=int, default=64,
        help="Same as visualize.py's flag of the same name -- removes small disconnected mask "
             "fragments after bilinear upsampling. 0 disables cleanup.",
    )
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
        )
        num_kept = track_scores.numel()
        scores = track_scores.tolist()
        print(f"  {num_kept} kept track(s), scores={[f'{s:.3f}' for s in scores]}")

        kept_masks_full = _refine_selected_masks(
            mask_logits,
            torch.arange(num_kept, device=mask_logits.device),
            output_size=(target_h, target_w),
            mask_threshold=args.mask_threshold,
            min_component_pixels=args.min_component_pixels,
        )  # (num_kept, T, target_h, target_w) bool

        video_dir = os.path.join(args.output_dir, f"video_{video_id}")
        for track_idx in range(num_kept):
            track_dir = os.path.join(video_dir, f"track_{track_idx}")
            os.makedirs(track_dir, exist_ok=True)
            num_written = 0
            for t in range(images.shape[0]):
                mask = kept_masks_full[track_idx, t]
                if mask.sum() < args.min_mask_pixels:
                    continue
                crop = _isolated_object_crop(images[t].cpu(), mask, args.bbox_padding)
                if crop is None:
                    continue
                crop.save(os.path.join(track_dir, f"frame_{t}.png"))
                num_written += 1
            print(f"  track_{track_idx} (score={scores[track_idx]:.3f}): wrote {num_written} crop(s) to {track_dir}/")

    print("\nDone.")


if __name__ == "__main__":
    main()

