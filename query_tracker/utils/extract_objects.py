"""
Standalone extraction script: runs the same windowed-inference pipeline as
visualize.py, then for every kept track writes per-frame object crops --
plain rectangular RGB crops of the predicted box region, padded -- as input
for a downstream multi-view reconstruction model (e.g. MV-SAM3D) that
expects one image per object per view, not full frames with an overlay.

Usage:
    python -m query_tracker.utils.extract_objects \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./extracted_objects \
        --num-videos 4 [--bbox-padding 0.1]

Writes, per video, per kept track:
    <output-dir>/video_<video_id>/track_<i>/frame_<t>.png
one RGB PNG per frame the track has a real (non-sentinel) predicted box in
(frames where the track wasn't detected are skipped entirely, not written
as blank crops), cropped to that frame's predicted box expanded by
--bbox-padding (fraction of the box's own width/height) and clipped to the
frame's bounds.

Note: unlike the mask-era version of this script, crops are plain
rectangles -- a box gives a crop REGION but not object/background
separation, so there's no alpha channel and no background removal. If
MV-SAM3D needs the background masked out, that's a separate future step
(e.g. an off-the-shelf background-removal model applied to this crop), not
something derivable from a box alone.

Shares all inference/postprocessing machinery with visualize.py (windowed
inference across trained-length windows with reset+reassociate tracking,
box-coordinate temporal smoothing) -- see that module's docstring for the
full rationale. This script only adds the final crop step; it does not
duplicate any inference logic.
"""

import argparse
import json
import os
import random

import torch
from PIL import Image

from query_tracker.config import CONFIG
from query_tracker.matcher import box_cxcywh_to_xyxy
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.utils.visualize import _run_windowed_inference, _smooth_track_boxes
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from vggt_omega.utils.load_fn import load_and_preprocess_images


def _padded_box_pixels(
    box_xyxy: tuple[float, float, float, float], padding_fraction: float, image_h: int, image_w: int,
) -> tuple[int, int, int, int]:
    """box_xyxy: (x1, y1, x2, y2) in [0,1]-normalized coordinates. Returns
    (left, top, right, bottom) pixel coordinates -- the box expanded by
    `padding_fraction` of its own width/height on each side, clipped to
    [0, image_w) x [0, image_h)."""
    x1, y1, x2, y2 = box_xyxy
    left, top, right, bottom = x1 * image_w, y1 * image_h, x2 * image_w, y2 * image_h

    pad_x = (right - left) * padding_fraction
    pad_y = (bottom - top) * padding_fraction
    left = max(int(round(left - pad_x)), 0)
    top = max(int(round(top - pad_y)), 0)
    right = min(int(round(right + pad_x)), image_w)
    bottom = min(int(round(bottom + pad_y)), image_h)
    return left, top, right, bottom


def _object_crop(
    frame_chw: torch.Tensor, box_xyxy: tuple[float, float, float, float], padding_fraction: float,
) -> Image.Image | None:
    """frame_chw: (3, H, W) float in [0, 1]. box_xyxy: (x1, y1, x2, y2) in
    [0,1]-normalized coordinates. Returns an RGB PIL Image cropped to the
    padded box, or None if the box is degenerate (zero width/height after
    clipping)."""
    image_h, image_w = frame_chw.shape[-2:]
    left, top, right, bottom = _padded_box_pixels(box_xyxy, padding_fraction, image_h, image_w)
    if right <= left or bottom <= top:
        return None

    frame_uint8 = (frame_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
    cropped = frame_uint8[top:bottom, left:right]
    return Image.fromarray(cropped, mode="RGB")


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
        help="Padding around each frame's predicted box, as a fraction of the box's own "
             "width/height (0.1 default = 10%% margin on each side, clipped to the frame).",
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
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Same as visualize.py's flag of the same name -- pass a negative value to disable NMS.",
    )
    parser.add_argument("--track-class-threshold", type=float, default=None,
        help="Threshold on per-track RECONSTRUCTABILITY (TrackClassHead). Default None = "
             "no filtering. Separate from --keep-threshold, which gates per-window "
             "objectness -- see visualize.py's _run_windowed_inference.")
    parser.add_argument("--min-box-area", type=float, default=CONFIG.eval.min_box_area)
    parser.add_argument(
        "--temporal-current-weight", type=float, default=0.7,
        help="Same as visualize.py's flag of the same name. 1.0 disables temporal smoothing.",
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
    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    for video in picked:
        video_id = video["id"]
        frame_paths = [os.path.join(frames_root, name) for name in video["file_names"]]
        print(f"video_id={video_id}: {len(frame_paths)} real frame(s)")

        images = load_and_preprocess_images(
            frame_paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)  # (T, 3, target_h, target_w)
        patch_h = images.shape[-2] // CONFIG.model.patch_size
        patch_w = images.shape[-1] // CONFIG.model.patch_size

        # track_frame_scores (per-frame classifier confidence) isn't used by
        # this script's crop-extraction output -- see export_mvsam3d.py for
        # a consumer that filters individual frames by confidence.
        track_boxes, track_scores, _track_frame_scores = _run_windowed_inference(
            model,
            images,
            patch_h,
            patch_w,
            window_size=args.window_size,
            window_overlap=args.window_overlap,
            keep_threshold=args.keep_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_box_area=args.min_box_area,
            track_class_threshold=args.track_class_threshold,
            track_match_iou=args.track_match_iou,
            query_slot_bonus=args.query_slot_bonus,
            query_slot_min_iou=args.query_slot_min_iou,
            min_track_windows=args.min_track_windows,
        )
        track_boxes = _smooth_track_boxes(track_boxes, current_frame_weight=args.temporal_current_weight)
        num_kept = track_scores.numel()
        scores = track_scores.tolist()
        print(f"  {num_kept} kept track(s), scores={[f'{s:.3f}' for s in scores]}")

        is_sentinel = (track_boxes.cpu() == sentinel).all(dim=-1)  # (T, num_kept)
        track_boxes_xyxy = box_cxcywh_to_xyxy(track_boxes.clamp(min=0.0, max=1.0)).cpu()

        video_dir = os.path.join(args.output_dir, f"video_{video_id}")
        for track_idx in range(num_kept):
            track_dir = os.path.join(video_dir, f"track_{track_idx}")
            os.makedirs(track_dir, exist_ok=True)
            num_written = 0
            for t in range(images.shape[0]):
                if is_sentinel[t, track_idx]:
                    continue
                box_xyxy = tuple(track_boxes_xyxy[t, track_idx].tolist())
                crop = _object_crop(images[t].cpu(), box_xyxy, args.bbox_padding)
                if crop is None:
                    continue
                crop.save(os.path.join(track_dir, f"frame_{t}.png"))
                num_written += 1
            print(f"  track_{track_idx} (score={scores[track_idx]:.3f}): wrote {num_written} crop(s) to {track_dir}/")

    print("\nDone.")


if __name__ == "__main__":
    main()

