"""
Standalone annotation sanity-check: overlays a YTVIS-style JSON's raw
ground-truth masks directly on the ORIGINAL, unmodified frame JPEGs (no
model preprocessing -- no aspect-ratio cropping, no resizing to a training
resolution) so annotation mistakes are visible on their own, not confounded
by any of this repo's own resize math.

Deliberately independent of ytvis_dataloader.py's YTVISDataset /
vggt_omega.utils.load_fn's crop-and-resize pipeline -- this is a check of
the ANNOTATIONS themselves, so it decodes each segmentation directly at the
frame's own native (height, width) via ytvis_dataloader._decode_segmentation
and draws straight onto the source JPEG, unchanged.

Usage:
    python -m query_tracker.utils.check_annotations \
        --annotations-path /path/to/annotations.json \
        --frames-root /path/to/frames \
        --output-dir ./annotation_check \
        [--video-id 42] [--max-frames 50] [--num-videos 10] [--seed 0] \
        [--as-video --fps 2]

If --video-id is omitted, checks every video the annotations JSON AND the
frames-root both have data for (skips videos whose frames weren't
transferred locally, e.g. if you only copied over one video's folder --
see the module docstring's use case), UNLESS --num-videos is also set, in
which case a random --num-videos-sized subset (seeded via --seed, for
reproducible picks) is checked instead -- useful for a quick visual spot
check across a large dataset without generating overlays for every single
video. Writes one overlay PNG per checked frame to
<output-dir>/video_<id>/frame_<t>.png, each GT track drawn as a distinct
filled color (not just an outline -- there's no prediction to visually
compete with here, so a filled region is easier to eyeball).

--as-video writes <output-dir>/video_<id>.mp4 instead (one MP4 per checked
video, frames in order at --fps), using the exact same MP4-writing logic as
visualize.py's _write_video (FFmpeg H.264/yuv420p when available, falling
back to OpenCV mp4v) -- see that function's docstring for why H.264 is
preferred over OpenCV's default encoder.

BOX-NATIVE ANNOTATIONS (post utils/convert_masks_to_boxes.py)
-----------------------------------------------------------------------
Also accepts a box-native annotations.json (the output of
utils/convert_masks_to_boxes.py: each annotation has a "bboxes" field --
per-frame [x, y, w, h] pixel coords or None -- instead of "segmentations"),
auto-detected per-annotation (checks for "bboxes" vs "segmentations", so a
file mixing both schemas across annotations, while not expected, would
still render each annotation correctly). This is the fast way to confirm a
convert_masks_to_boxes.py conversion actually worked: run this script on
the ORIGINAL mask annotations.json, then again on the converted
annotations_boxes.json, and confirm the drawn regions land in the same
places (filled blob vs. its bounding rectangle).
"""

import argparse
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from query_tracker.utils.visualize import _write_video
from query_tracker.ytvis_dataloader import _decode_segmentation

_COLORS = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0),
    (175, 82, 222), (255, 214, 10), (90, 200, 250), (255, 45, 85),
]


def _overlay_gt_tracks(
    frame_path: str,
    track_masks: list[np.ndarray | None],
    track_boxes: list[list[float] | None],
    track_ids: list[int],
) -> Image.Image:
    """frame_path: path to the original frame JPEG (opened at its native
    resolution, untouched). track_masks[i]/track_boxes[i]: exactly one of
    the two is non-None per track (mask -> filled alpha-blended region,
    box -> [x,y,w,h] pixel rect -> outlined rectangle, since there's no
    per-pixel region to fill for a box). Returns an RGB PIL Image with each
    track drawn in a distinct color and its annotation id labeled near the
    drawn region's top-left corner."""
    with Image.open(frame_path) as img:
        base = img.convert("RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for i, (mask, box, track_id) in enumerate(zip(track_masks, track_boxes, track_ids)):
        color = _COLORS[i % len(_COLORS)]

        if box is not None:
            x, y, w, h = box
            label_pos = (int(x), max(int(y) - 12, 0))
            draw.rectangle([x, y, x + w, y + h], outline=color + (255,), width=3)
        elif mask is not None and mask.any():
            ys, xs = np.nonzero(mask)
            mask_img = Image.fromarray((mask.astype(np.uint8) * 140), mode="L")
            color_layer = Image.new("RGBA", base.size, color + (0,))
            color_layer.putalpha(mask_img)
            overlay = Image.alpha_composite(overlay, color_layer)
            draw = ImageDraw.Draw(overlay)
            label_pos = (int(xs.min()), max(int(ys.min()) - 12, 0))
        else:
            continue  # absent in this frame

        label = f"id={track_id}"
        draw.rectangle(
            [label_pos, (label_pos[0] + 7 * len(label), label_pos[1] + 11)], fill=color + (200,)
        )
        draw.text(label_pos, label, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style annotations.json.")
    parser.add_argument(
        "--frames-root", required=True,
        help="Directory that video[\"file_names\"] entries are relative to.",
    )
    parser.add_argument("--output-dir", default="./annotation_check")
    parser.add_argument(
        "--video-id", type=int, default=None,
        help="Only check this video id. Default: check every video whose frames are actually "
             "present under --frames-root (skips the rest, e.g. if you only transferred one "
             "video's frames locally).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=50,
        help="Cap on frames checked per video (50 default), evenly spaced across the video's "
             "real length if it has more frames than this.",
    )
    parser.add_argument(
        "--num-videos", type=int, default=None,
        help="Randomly sample this many videos to check instead of every video in the "
             "annotations file. Ignored if --video-id is set. Default: check every video.",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for --num-videos sampling (0 default, for reproducible picks).",
    )
    parser.add_argument(
        "--as-video", action="store_true",
        help="Write one MP4 per checked video (<output-dir>/video_<id>.mp4) instead of one PNG "
             "per frame -- same MP4-writing logic as visualize.py's _write_video.",
    )
    parser.add_argument(
        "--force-masks", action="store_true",
        help="Always draw filled masks (decoded from \"segmentations\") even if an annotation "
             "also has a \"bboxes\" field -- by default, an annotation with BOTH keys present "
             "(e.g. a file where some upstream step computed boxes alongside masks rather than "
             "replacing them, unlike convert_masks_to_boxes.py's output which deletes "
             "\"segmentations\") draws the box, not the mask. Use this to force the mask view "
             "regardless.",
    )
    parser.add_argument(
        "--fps", type=float, default=2.0,
        help="Frames per second for --as-video output (2.0 default -- matches visualize.py's "
             "default, deliberately slow since these are sparsely-sampled annotation frames, not "
             "real playback speed).",
    )
    args = parser.parse_args()

    with open(args.annotations_path) as f:
        data = json.load(f)

    videos_by_id = {v["id"]: v for v in data["videos"]}
    anns_by_video_id: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

    if args.video_id is not None:
        if args.video_id not in videos_by_id:
            raise ValueError(f"video_id {args.video_id} not found in {args.annotations_path}")
        candidate_ids = [args.video_id]
    else:
        candidate_ids = list(videos_by_id.keys())
        if args.num_videos is not None:
            rng = random.Random(args.seed)
            candidate_ids = rng.sample(candidate_ids, k=min(args.num_videos, len(candidate_ids)))

    os.makedirs(args.output_dir, exist_ok=True)
    checked_any = False

    for video_id in candidate_ids:
        video = videos_by_id[video_id]
        file_names = video["file_names"]
        first_frame_path = os.path.join(args.frames_root, file_names[0])
        if not os.path.isfile(first_frame_path):
            if args.video_id is not None:
                raise FileNotFoundError(
                    f"video_id {video_id}: frame not found at {first_frame_path} -- check "
                    f"--frames-root."
                )
            continue  # frames not transferred locally for this video -- skip silently

        checked_any = True
        annotations = anns_by_video_id.get(video_id, [])
        raw_h, raw_w = video["height"], video["width"]
        num_frames = len(file_names)

        frame_indices = list(range(num_frames))
        if num_frames > args.max_frames:
            frame_indices = sorted(set(
                np.linspace(0, num_frames - 1, args.max_frames).round().astype(int).tolist()
            ))

        print(f"video_id={video_id}: {num_frames} frame(s), {len(annotations)} GT track(s), "
              f"checking {len(frame_indices)} frame(s)")

        track_ids = [ann["id"] for ann in annotations]

        if not args.as_video:
            video_dir = os.path.join(args.output_dir, f"video_{video_id}")
            os.makedirs(video_dir, exist_ok=True)

        num_written = 0
        video_frames: list[Image.Image] = []
        for t in frame_indices:
            frame_path = os.path.join(args.frames_root, file_names[t])
            if not os.path.isfile(frame_path):
                print(f"  WARNING: frame {t} not found at {frame_path}, skipping")
                continue
            use_box = [("bboxes" in ann) and not args.force_masks for ann in annotations]
            track_masks = [
                None if use_box[i]
                else _decode_segmentation(ann["segmentations"][t], raw_h, raw_w).astype(bool)
                for i, ann in enumerate(annotations)
            ]
            track_boxes = [
                ann["bboxes"][t] if use_box[i] else None
                for i, ann in enumerate(annotations)
            ]
            overlay = _overlay_gt_tracks(frame_path, track_masks, track_boxes, track_ids)
            if args.as_video:
                video_frames.append(overlay)
            else:
                overlay.save(os.path.join(video_dir, f"frame_{t}.png"))
            num_written += 1

        if args.as_video:
            if video_frames:
                out_path = os.path.join(args.output_dir, f"video_{video_id}.mp4")
                _write_video(video_frames, out_path, fps=args.fps)
                print(f"  wrote {num_written} frame(s) to {out_path}")
            else:
                print(f"  no frames found for video_id={video_id}, skipping MP4 write")
        else:
            print(f"  wrote {num_written} frame(s) to {video_dir}/")

    if not checked_any:
        print(
            f"No videos checked -- no video's frames were found under {args.frames_root}. "
            f"If you only transferred a subset of videos locally, pass --video-id to target one "
            f"specifically, or confirm --frames-root is correct."
        )

    print("\nDone.")


if __name__ == "__main__":
    main()

