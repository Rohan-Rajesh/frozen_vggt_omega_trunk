"""
Standalone spot-check: samples a random subset of Qwen-flagged BAD
annotations (see vlm_annotation_check.py's --output-path JSONL) and writes
one JPEG per sampled entry -- the same padded, mask-overlaid crop
vlm_annotation_check.py itself sent to the VLM (reusing its
_crop_with_overlay/_padding_pixels directly, so what you see here is
EXACTLY what Qwen judged), with the stated rejection reason drawn as a
text label on the image.

The natural next step after a VLM check run: visually verify a sample of
Qwen's rejections actually look wrong before trusting/acting on the full
discard list -- this script does not modify annotations.json or the
discard list itself, purely a review aid.

Usage:
    python -m query_tracker.utils.visualize_vlm_flags \
        --bad-annotations-path ./temp/nymeria_valid_ann_offenders.jsonl \
        --annotations-path ./annotations/nymeria/masks/valid.json \
        --frames-root /path/to/frames \
        --output-dir ./diag_out/vlm_flag_review \
        --num-images 30 \
        [--seed 0] [--base-padding-pixels 2000] [--min-padding-pixels 5] \
        [--max-padding-pixels 150] [--max-crop-side 512]
"""

import argparse
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

from query_tracker.utils.vlm_annotation_check import _crop_with_overlay
from query_tracker.ytvis_dataloader import _decode_segmentation


def _load_bad_records(bad_annotations_path: str) -> list[dict]:
    """Reads vlm_annotation_check.py's --output-path JSONL (one
    {video_id, ann_id, frame_idx, reason} dict per line -- every entry
    already fully identifies one specific (annotation, frame) pair to
    revisit, no aggregation across frames needed)."""
    records = []
    with open(bad_annotations_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _draw_reason_label(image: Image.Image, reason: str) -> Image.Image:
    """Draws `reason` as a wrapped text label with a background band across
    the top of `image` (RGB, mutated in place via a copy) -- keeps the
    crop itself fully visible below the label rather than overlapping it,
    since a rejection reason can run to a full sentence, unlike
    check_annotations.py's short "id=N" labels."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # Simple word-wrap to the crop's own width, using PIL's own text measurement.
    max_width = image.width - 8
    words = reason.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    line_height = 12
    band_height = 4 + line_height * len(lines) + 4
    draw.rectangle([0, 0, image.width, band_height], fill=(0, 0, 0, 220))
    for i, line in enumerate(lines):
        draw.text((4, 4 + i * line_height), line, fill=(255, 255, 255), font=font)
    return image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bad-annotations-path", required=True,
        help="Path to vlm_annotation_check.py's --output-path JSONL (BAD-flagged entries only).",
    )
    parser.add_argument("--annotations-path", required=True, help="Path to the YTVIS-style annotations.json the VLM check ran against.")
    parser.add_argument(
        "--frames-root", required=True,
        help="Directory that video[\"file_names\"] entries are relative to.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to write sampled JPEGs to.")
    parser.add_argument("--num-images", type=int, required=True, help="Number of BAD-flagged entries to randomly sample.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling (0 default, for reproducible picks).")
    parser.add_argument(
        "--base-padding-pixels", type=float, default=2000.0,
        help="Same padding formula as vlm_annotation_check.py -- should match whatever values that "
             "script was actually run with, so the crop you see here matches what Qwen saw exactly.",
    )
    parser.add_argument("--min-padding-pixels", type=float, default=5.0)
    parser.add_argument("--max-padding-pixels", type=float, default=150.0)
    parser.add_argument("--max-crop-side", type=int, default=512)
    args = parser.parse_args()

    print(f"Loading {args.bad_annotations_path} ...")
    bad_records = _load_bad_records(args.bad_annotations_path)
    print(f"{len(bad_records)} bad-flagged record(s) found.")
    if not bad_records:
        print("Nothing to sample.")
        return

    rng = random.Random(args.seed)
    sample_size = min(args.num_images, len(bad_records))
    sampled = rng.sample(bad_records, k=sample_size)
    print(f"Sampling {sample_size} record(s)...")

    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)
    videos_by_id = {v["id"]: v for v in data["videos"]}
    anns_by_id = {ann["id"]: ann for ann in data["annotations"]}

    os.makedirs(args.output_dir, exist_ok=True)
    num_written = 0
    for record in sampled:
        video_id, ann_id, frame_idx = record["video_id"], record["ann_id"], record["frame_idx"]
        reason = record.get("reason", "")

        video = videos_by_id.get(video_id)
        ann = anns_by_id.get(ann_id)
        if video is None or ann is None:
            print(f"  WARNING: video_id={video_id} or ann_id={ann_id} not found in "
                  f"{args.annotations_path}, skipping")
            continue

        frame_path = os.path.join(args.frames_root, video["file_names"][frame_idx])
        if not os.path.isfile(frame_path):
            print(f"  WARNING: frame not found at {frame_path}, skipping video_id={video_id} "
                  f"ann_id={ann_id} frame={frame_idx}")
            continue

        height, width = video["height"], video["width"]
        mask = _decode_segmentation(ann["segmentations"][frame_idx], height, width).astype(bool)
        crop = _crop_with_overlay(
            frame_path, mask, args.base_padding_pixels, args.min_padding_pixels,
            args.max_padding_pixels, args.max_crop_side,
        )
        if crop is None:
            print(f"  WARNING: empty mask for video_id={video_id} ann_id={ann_id} frame={frame_idx}, skipping")
            continue

        labeled = _draw_reason_label(crop, reason)
        out_name = f"video_{video_id}_ann_{ann_id}_frame_{frame_idx}.jpg"
        labeled.save(os.path.join(args.output_dir, out_name), quality=90)
        num_written += 1

    print(f"\nWrote {num_written} image(s) to {args.output_dir}/")


if __name__ == "__main__":
    main()

