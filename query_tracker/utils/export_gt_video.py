"""
Standalone GT-only export script: draws ground-truth track boxes (no model,
no checkpoint, no inference at all) for one or more videos from a YTVIS-style
test_root, and writes each as either per-frame PNGs or a stitched MP4.

Unlike visualize.py's --show-gt (which overlays GT on top of a required
model's predictions), this script never loads QueryTracker -- it only reads
test_root/annotations.json and test_root/frames/, so it works without a
trained checkpoint and runs instantly (no forward passes).

Usage:
    # A single specific video by its annotations.json "id":
    python -m query_tracker.utils.export_gt_video \
        --test-root-path /path/to/test_root \
        --video-id 17 \
        --output-dir ./gt_viz_out

    # N random videos instead, stitched to MP4 (needs FFmpeg -- see --as-video below):
    python -m query_tracker.utils.export_gt_video \
        --test-root-path /path/to/test_root \
        --num-videos 4 --seed 0 --as-video \
        --output-dir ./gt_viz_out

Exactly one of --video-id or --num-videos selects videos. By default each
video is written as a directory of per-frame PNGs, <output-dir>/
video_<video_id>_gt/frame_<t>.png; pass --as-video to instead write a single
stitched <output-dir>/video_<video_id>_gt.mp4 (see visualize.py's
_write_video docstring -- without FFmpeg installed, its OpenCV mp4v fallback
can decode as solid green/garbled blocks in some players (QuickTime/Quick
Look/browsers) even though the file is technically valid; PNGs are the safe
default here specifically because this script has no other visual QA step
before you look at the output). GT track boxes are drawn as white outlines
via visualize.py's _draw_gt_outlines (color/style matches that script's
--show-gt overlay, for a consistent visual language) directly over the
video's real (unresized, unpreprocessed) frames -- no load_and_preprocess_images
crop/resize step is needed since there's no model input to shape, and boxes
are resolution-independent once normalized.

Reuses _load_gt_boxes/_draw_gt_outlines/_write_video from visualize.py by
import rather than duplicating GT-decoding or video-writing logic.
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image

from query_tracker.utils.visualize import _draw_gt_outlines, _load_gt_boxes, _write_video


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-root-path", required=True,
        help="A YTVIS-style dataset root (test_root/annotations.json + test_root/frames/).",
    )
    parser.add_argument(
        "--video-id", type=int, default=None,
        help="Export exactly this video (its annotations.json \"id\"). Mutually exclusive "
             "with --num-videos.",
    )
    parser.add_argument(
        "--num-videos", type=int, default=None,
        help="Export this many randomly selected videos (seeded by --seed). Mutually "
             "exclusive with --video-id.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for --num-videos selection.")
    parser.add_argument("--output-dir", default="./gt_viz_out")
    parser.add_argument(
        "--as-video", action="store_true",
        help="Save a single stitched <output-dir>/video_<video_id>_gt.mp4 per clip instead of "
             "the default per-frame PNG directory. Without FFmpeg installed, the OpenCV mp4v "
             "fallback this uses (see _write_video) can render as solid green/garbled blocks "
             "in some players -- install FFmpeg (e.g. `brew install ffmpeg`) for reliable "
             "H.264 output before relying on this flag.",
    )
    parser.add_argument(
        "--fps", type=float, default=2.0,
        help="Playback frame rate for --as-video (2.0 default -- keeps each frame visible "
             "instead of flashing by; matches visualize.py's own default).",
    )
    args = parser.parse_args()

    if (args.video_id is None) == (args.num_videos is None):
        raise ValueError("Exactly one of --video-id or --num-videos must be set.")

    with open(os.path.join(args.test_root_path, "annotations.json")) as f:
        gt_data = json.load(f)
    videos = gt_data["videos"]

    anns_by_video_id = {}
    for ann in gt_data["annotations"]:
        anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

    if args.video_id is not None:
        picked = [v for v in videos if v["id"] == args.video_id]
        if not picked:
            raise ValueError(f"No video with id={args.video_id} found in {args.test_root_path}/annotations.json")
    else:
        rng = random.Random(args.seed)
        picked = rng.sample(videos, k=min(args.num_videos, len(videos)))

    frames_root = os.path.join(args.test_root_path, "frames")
    os.makedirs(args.output_dir, exist_ok=True)

    for video in picked:
        video_id = video["id"]
        frame_paths = [os.path.join(frames_root, name) for name in video["file_names"]]
        print(f"video_id={video_id}: {len(frame_paths)} real frame(s)")

        gt_boxes_full = _load_gt_boxes(video, anns_by_video_id.get(video_id, []))  # (num_gt_tracks, T_full, 4)
        print(f"  {gt_boxes_full.shape[0]} GT track(s)")
        if gt_boxes_full.shape[0] > 0 and gt_boxes_full.shape[1] != len(frame_paths):
            print(
                f"  WARNING: GT has {gt_boxes_full.shape[1]} frame(s) but {len(frame_paths)} "
                f"real frame(s) exist -- annotations.json disagrees with the actual frame "
                f"count; skipping GT overlay for this video to avoid misaligned frames."
            )
            gt_boxes_full = np.zeros((0, 0, 4), dtype=np.float32)

        frame_imgs = []
        for t, frame_path in enumerate(frame_paths):
            with Image.open(frame_path) as img:
                frame_img = img.convert("RGB").copy()
            if gt_boxes_full.shape[0] > 0:
                frame_img = _draw_gt_outlines(frame_img, gt_boxes_full[:, t])
            frame_imgs.append(frame_img)

        if args.as_video:
            out_path = os.path.join(args.output_dir, f"video_{video_id}_gt.mp4")
            _write_video(frame_imgs, out_path, fps=args.fps)
            print(f"  saved {len(frame_imgs)}-frame video to {out_path}")
        else:
            video_dir = os.path.join(args.output_dir, f"video_{video_id}_gt")
            os.makedirs(video_dir, exist_ok=True)
            for t, frame_img in enumerate(frame_imgs):
                frame_img.save(os.path.join(video_dir, f"frame_{t}.png"))
            print(f"  saved {len(frame_imgs)} frame(s) to {video_dir}/")

    print("\nDone.")


if __name__ == "__main__":
    main()

