"""
Standalone export script: picks random videos from a YTVIS-style test_root
(same input structure as visualize.py), runs the same windowed box-regression
inference visualize.py uses, and writes the result in MV-SAM3D's expected
input structure instead of drawing box overlays.

MV-SAM3D structure (see https://github.com/... MV-SAM3D's own README):
    your_scene/
        images/        0.png, 1.png, ...   (RGB frames)
        mug/           0.png, 1.png, ...   (RGBA, alpha = mug)
        keyboard/      0.png, 1.png, ...
Each object folder's name is passed as --mask_prompt; RGB and mask share a
filename (same stem AND extension); one mask per view, frame counts match
within one object's own folder.

THIS SCRIPT'S OUTPUT LAYOUT
-----------------------------------------------------------------------
    root/
      frames/
        <video_id>_<frame_idx>.png, ...   -- EVERY video's EVERY real frame,
                                              shared across all objects/videos
      video_<video_id>/
        object_0/
          images/0.png -> ../../frames/<video_id>_<frame_idx>.png  (symlink)
          object_0/0.png                                            (RGBA)
          images/1.png -> ...
          object_0/1.png
        object_1/
          ...
      video_<video_id2>/
        ...

Why this shape, not one flat MV-SAM3D scene per object with its own private
image copies:
  - Objects come and go across a video's frames (this model tracks objects
    that may not be present in every frame -- see ABSENT_BOX_SENTINEL), so
    each object's own images/ folder only contains the frames it's actually
    present in, renumbered contiguously from 0 (MV-SAM3D's own example uses
    plain, non-zero-padded, gapless integers) -- NOT the original video
    frame index, which would leave gaps MV-SAM3D isn't shown handling.
  - root/frames/ holds every video's frames ONCE as real PNGs (converted
    once from whatever load_and_preprocess_images produces -- see
    "WHY PNG, WHY PREPROCESSED, NOT ORIGINAL-RESOLUTION" below), and every
    object's images/ folder SYMLINKS into that shared pool instead of
    duplicating full-resolution image data once per object -- a single
    frame with 5 co-present tracked objects would otherwise be copied 5x.
  - images/ and the object/ mask folder need the SAME extension (.png) on
    both sides for filenames to genuinely match (not just share a stem) --
    frames/ is pre-converted to PNG once up front specifically so the
    symlinked images/ files are real .png symlinks, not .jpg symlinks
    sitting next to a mismatched .png mask.

WHY PNG, WHY PREPROCESSED, NOT ORIGINAL-RESOLUTION
-----------------------------------------------------------------------
The model's predicted boxes are normalized [0,1] against whatever resolution
load_and_preprocess_images actually resized/cropped each frame to (see
compute_target_shape) -- NOT the original source frame's resolution. Saving
the PREPROCESSED tensor (what the model actually saw) as root/frames/*.png
means a box normalized to [0,1] maps correctly onto the saved image's own
pixel dimensions with no further remapping; saving the original-resolution
source image instead would require re-deriving and applying the exact same
crop+resize the model used, for no benefit MV-SAM3D would actually use.

WHY BOX-FILLED ALPHA, NOT A REAL SEGMENTATION MASK
-----------------------------------------------------------------------
This model predicts BOUNDING BOXES, not pixel-wise masks (see query_head.py's
module docstring, "BOX REGRESSION, NOT MASK PREDICTION" -- the whole point of
this session's mask-to-box conversion). There is no per-pixel foreground
probability to threshold. Each object's RGBA mask here is therefore the
predicted box's own rectangular region filled solid (alpha=255 inside the
box, alpha=0 outside) over the real RGB pixels -- a real crop region with a
real (if imprecise, non-silhouette-accurate) foreground flag, not a true
segmentation. If MV-SAM3D needs pixel-accurate silhouettes, a separate
mask-refinement pass (e.g. SAM prompted by this box) would need to run on
this output; out of scope here.

--keep-threshold: TWO SEPARATE FILTERS, ANSWERING DIFFERENT QUESTIONS
-----------------------------------------------------------------------
--keep-threshold is applied TWICE, at two granularities, against two
genuinely different signals:

  1. Track-level RECONSTRUCTABILITY (_run_windowed_inference's
     track_scores): TrackClassHead's verdict on the whole assembled track
     -- "is this object worth reconstructing?" -- read bidirectionally
     from the track's entire box trajectory, one score per track, no time
     axis. A track scoring at or below --keep-threshold is dropped
     entirely. This is the decision that corresponds to what the
     annotation pipeline actually labels (judge_accepted vs
     judge_rejected), and it is what MV-SAM3D should receive objects for.

  2. Per-frame OCCUPANCY (track_frame_scores): box_head's objectness at
     that specific frame -- "is the object actually visible here?" Even a
     track that is clearly worth reconstructing can have individual frames
     where the object is occluded or motion-blurred; those frames are
     excluded from that object's images/ and mask output (no symlink, no
     RGBA file, not counted in the contiguous renumbering) while the rest
     of the track is unaffected. Distinct from a frame the track was never
     predicted in at all (ABSENT_BOX_SENTINEL), which the is_present check
     already excludes regardless of score.

These were a single conflated signal before the per-frame class_head was
removed -- see query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY" and
track_class_head.py's module docstring.

Usage:
    python -m query_tracker.utils.export_mvsam3d \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./mvsam3d_out \
        --num-videos 4 [--window-size 5] [--seed 0]

Shares ALL inference/windowing machinery with visualize.py (windowed
inference across trained-length windows with reset+reassociate tracking, the
same CLI knobs) -- see that module's docstring for the full rationale behind
--window-size/--window-overlap/etc. This script only changes the OUTPUT
stage (MV-SAM3D directory structure instead of box-overlay images/video).
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image

from query_tracker.config import CONFIG
from query_tracker.matcher import box_cxcywh_to_xyxy
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.utils.visualize import _run_windowed_inference, _smooth_track_boxes
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from vggt_omega.utils.load_fn import load_and_preprocess_images


def _save_preprocessed_frames_as_png(
    images: torch.Tensor, video_id, frames_root: str,
) -> list[str]:
    """images: (T, 3, H, W) float in [0,1], the PREPROCESSED frames (see
    module docstring, "WHY PNG, WHY PREPROCESSED"). Saves each as
    frames_root/<video_id>_<frame_idx>.png (frame_idx zero-padded to 6
    digits purely for readable directory listings -- MV-SAM3D never sees
    these names directly, only the per-object symlinked/renumbered names).
    Returns the list of saved absolute paths, one per frame, in order.
    Skips re-saving a frame that already exists (a video can be re-exported,
    or two videos could in principle share a frame path prefix -- cheap
    idempotency, not a correctness requirement)."""
    os.makedirs(frames_root, exist_ok=True)
    paths = []
    for frame_idx in range(images.shape[0]):
        out_path = os.path.join(frames_root, f"{video_id}_{frame_idx:06d}.png")
        if not os.path.isfile(out_path):
            frame_uint8 = (images[frame_idx].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            Image.fromarray(frame_uint8, mode="RGB").save(out_path)
        paths.append(os.path.abspath(out_path))
    return paths


def _box_filled_rgba(
    rgb: np.ndarray, box_xyxy: tuple[float, float, float, float],
) -> Image.Image:
    """rgb: (H, W, 3) uint8 array, the frame's already-decoded RGB pixels
    (see _load_rgb_cached -- callers should decode each frame's PNG ONCE and
    reuse the array across every object/frame-index that needs it, rather
    than re-opening the file per object, since many objects share frames).
    box_xyxy: [0,1]-normalized (x1, y1, x2, y2). Returns an RGBA image: the
    real RGB pixels everywhere, with alpha=255 inside the (pixel-space) box
    region and alpha=0 outside -- see module docstring, "WHY BOX-FILLED
    ALPHA, NOT A REAL SEGMENTATION MASK"."""
    height, width = rgb.shape[:2]

    x1, y1, x2, y2 = box_xyxy
    px1 = max(0, min(width, round(x1 * width)))
    py1 = max(0, min(height, round(y1 * height)))
    px2 = max(0, min(width, round(x2 * width)))
    py2 = max(0, min(height, round(y2 * height)))

    alpha = np.zeros((height, width), dtype=np.uint8)
    if px2 > px1 and py2 > py1:
        alpha[py1:py2, px1:px2] = 255

    rgba = np.dstack([rgb, alpha])
    return Image.fromarray(rgba, mode="RGBA")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-root-path", required=True,
        help="A YTVIS-style dataset root (test_root/annotations.json + test_root/frames/); "
             "--num-videos random videos are picked from it.",
    )
    parser.add_argument("--vggt-checkpoint-path", required=True)
    parser.add_argument("--query-tracker-checkpoint", required=True)
    parser.add_argument("--output-dir", default="./mvsam3d_out")
    parser.add_argument("--num-videos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for video selection.")
    parser.add_argument(
        "--window-size", type=int, default=CONFIG.data.num_frames,
        help="Same as visualize.py's flag of the same name -- max frames per forward() call.",
    )
    parser.add_argument("--window-overlap", type=int, default=2)
    parser.add_argument("--track-match-iou", type=float, default=0.3)
    parser.add_argument("--query-slot-bonus", type=float, default=0.2)
    parser.add_argument("--query-slot-min-iou", type=float, default=0.05)
    parser.add_argument("--min-track-windows", type=int, default=2)
    parser.add_argument("--verbose-windows", action="store_true")
    parser.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Same as visualize.py's flag of the same name -- pass a negative value to disable NMS.",
    )
    parser.add_argument(
        "--min-box-area", type=float, default=0.004,
        help="Minimum box area, normalized [0,1] (fraction of frame area) -- a kept track's "
             "AVERAGE box area across the frames it appears in must clear this to survive "
             "(see postprocess.py's min_box_area). Default 0.004 is ~32x32px at the model's "
             "512x512 working resolution -- large enough to carry real appearance signal for "
             "a downstream reconstruction model, small enough to keep most real small objects. "
             "Deliberately higher than CONFIG.eval.min_box_area "
             f"({CONFIG.eval.min_box_area}, ~10x10px) which other scripts use -- MV-SAM3D export "
             "specifically needs objects substantial enough to be worth reconstructing, not just "
             "detectable.",
    )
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
    frames_root = os.path.join(args.test_root_path, "frames")

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path, patch_size=CONFIG.model.patch_size).to(device)
    state = load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()
    print(f"Loaded checkpoint from step {state.get('step', '?')}")

    shared_frames_dir = os.path.join(args.output_dir, "frames")
    os.makedirs(args.output_dir, exist_ok=True)
    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    for video in picked:
        video_id = video["id"]
        source_frame_paths = [os.path.join(frames_root, name) for name in video["file_names"]]
        print(f"video_id={video_id}: {len(source_frame_paths)} real frame(s)")

        images = load_and_preprocess_images(
            source_frame_paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)  # (T, 3, target_h, target_w)
        patch_h = images.shape[-2] // CONFIG.model.patch_size
        patch_w = images.shape[-1] // CONFIG.model.patch_size

        track_boxes, track_scores, track_frame_scores = _run_windowed_inference(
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
            verbose=args.verbose_windows,
        )
        # track_frame_scores captured BEFORE _smooth_track_boxes -- that call
        # only smooths BOX coordinates, has no effect on (and no smoothed
        # equivalent of) per-frame classifier confidence, so the raw
        # per-frame scores are exactly what should gate frame-level keeping.
        track_boxes = _smooth_track_boxes(track_boxes, current_frame_weight=args.temporal_current_weight)
        num_kept = track_scores.numel()
        print(f"  {num_kept} kept detection(s), scores={[f'{s:.3f}' for s in track_scores.tolist()]}")
        if num_kept == 0:
            print("  no objects kept, skipping this video")
            continue

        # Save every real frame ONCE as a shared, model-resolution PNG (see
        # module docstring, "WHY PNG, WHY PREPROCESSED") -- reused by every
        # object's images/ symlinks below, never duplicated per object.
        saved_frame_paths = _save_preprocessed_frames_as_png(images, video_id, shared_frames_dir)

        # Decode each frame's RGB pixels ONCE here (straight from the
        # in-memory `images` tensor, not by re-reading saved_frame_paths off
        # disk) and reuse the same array for every object that touches that
        # frame below. Previously _box_filled_rgba re-opened and re-decoded
        # the PNG from disk on every (object, frame) pair -- with several
        # co-present objects per video that's the dominant cost, not the
        # forward pass, since inference finishes well before this loop does.
        frame_rgb_arrays = [
            (images[t].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            for t in range(images.shape[0])
        ]

        is_present = (track_boxes.cpu() != sentinel).any(dim=-1)  # (T, num_kept)
        track_boxes_xyxy = box_cxcywh_to_xyxy(track_boxes.clamp(min=0.0, max=1.0)).cpu()
        track_frame_scores = track_frame_scores.cpu()  # (T, num_kept)

        video_dir = os.path.join(args.output_dir, f"video_{video_id}")
        for track_idx in range(num_kept):
            object_dir = os.path.join(video_dir, f"object_{track_idx}")
            images_dir = os.path.join(object_dir, "images")
            mask_dir = os.path.join(object_dir, f"object_{track_idx}")
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(mask_dir, exist_ok=True)

            local_idx = 0  # contiguous renumbering, see module docstring
            skipped_low_confidence = 0
            for t in range(images.shape[0]):
                if not is_present[t, track_idx]:
                    continue
                # Per-frame gate on top of the whole-track keep_threshold
                # filtering _run_windowed_inference already applied -- a
                # track can clear the AVERAGE keep_threshold across every
                # window it appeared in while still having individual weak
                # frames (e.g. briefly occluded, motion blur); this drops
                # just those specific frames from the exported object rather
                # than keeping (or discarding) the whole track uniformly.
                if track_frame_scores[t, track_idx] <= args.keep_threshold:
                    skipped_low_confidence += 1
                    continue

                image_link_path = os.path.join(images_dir, f"{local_idx}.png")
                if not os.path.lexists(image_link_path):
                    os.symlink(saved_frame_paths[t], image_link_path)

                box_xyxy = tuple(track_boxes_xyxy[t, track_idx].tolist())
                rgba = _box_filled_rgba(frame_rgb_arrays[t], box_xyxy)
                rgba.save(os.path.join(mask_dir, f"{local_idx}.png"))

                local_idx += 1

            skip_note = f", {skipped_low_confidence} frame(s) skipped (below keep_threshold)" if skipped_low_confidence else ""
            print(f"  object_{track_idx} (score={track_scores[track_idx]:.3f}): "
                  f"{local_idx} frame(s) -> {object_dir}/{skip_note}")

    print("\nDone.")


if __name__ == "__main__":
    main()

