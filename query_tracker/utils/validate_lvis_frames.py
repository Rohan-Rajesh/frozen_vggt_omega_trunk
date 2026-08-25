"""
Standalone validator, specific to convert_lvis_to_ytvis.py's output:
exhaustively checks that every image referenced by a converted LVIS ->
YTVIS-style annotations.json actually exists under --frames-root.

WHY THIS IS SEPARATE FROM validate_ytvis.py
-----------------------------------------------------------------------
validate_ytvis.py's frame-existence check only samples up to
--max-videos-to-check videos (default 50) and only checks each video's
FIRST frame -- a fast sanity check, not an exhaustive scan. That's the
wrong tool for LVIS conversions specifically: convert_lvis_to_ytvis.py
warns about missing images at conversion time (it doesn't fail), so a
converted annotations.json can reference thousands of images that were
never actually verified present -- e.g. this repo's own experience where
an LVIS val split's images come from BOTH COCO's train2017 and val2017
pools, and only one pool had been downloaded, silently leaving ~75% of the
referenced images missing until checked directly. Since every LVIS-derived
video has exactly one frame (length=1, see convert_lvis_to_ytvis.py's
docstring), checking "every video's first frame" IS checking every frame
here -- but doing it exhaustively (not sampled) is the point: you want to
know the COMPLETE list of missing images before a training run silently
fails partway through (or, worse, silently skips/errors per-sample without
you noticing which fraction is actually affected).

Usage:
    python -m query_tracker.utils.validate_lvis_frames \
        --annotations-path /path/to/lvis/valid/annotations1.json \
        --frames-root /path/to/lvis/valid/frames \
        [--output-missing-csv missing_images.csv]

Exits nonzero if any referenced image is missing, so it's usable as a
pre-training gate in a job script (e.g. `... || exit 1`).
"""

import argparse
import csv
import json
import os
import sys


def find_missing_frames(data: dict, frames_root: str) -> list[dict]:
    """Returns a list of {"video_id", "file_name", "expected_path"} dicts,
    one per referenced frame not found on disk. Checks every file_names
    entry of every video (not just the first), since a video could in
    principle reference more than one frame even though LVIS conversions
    always produce length=1 videos -- this stays correct either way."""
    missing = []
    for video in data["videos"]:
        video_id = video.get("id", "?")
        for file_name in video.get("file_names", []):
            expected_path = os.path.join(frames_root, file_name)
            if not os.path.isfile(expected_path):
                missing.append({
                    "video_id": video_id,
                    "file_name": file_name,
                    "expected_path": expected_path,
                })
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a converted LVIS -> YTVIS-style annotations.json.")
    parser.add_argument("--frames-root", required=True, help="Directory that file_names entries are relative to.")
    parser.add_argument(
        "--output-missing-csv", default=None,
        help="If set, write the full list of missing (video_id, file_name, expected_path) rows to "
             "this CSV, so you can e.g. diff against your downloaded COCO pools to figure out "
             "which split(s) still need downloading.",
    )
    args = parser.parse_args()

    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    total_videos = len(data["videos"])
    total_frames = sum(len(v.get("file_names", [])) for v in data["videos"])
    print(f"Checking {total_frames} frame(s) across {total_videos} video(s) against {args.frames_root} ...")

    missing = find_missing_frames(data, args.frames_root)

    if args.output_missing_csv and missing:
        with open(args.output_missing_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["video_id", "file_name", "expected_path"])
            writer.writeheader()
            writer.writerows(missing)
        print(f"Wrote {len(missing)} missing row(s) to {args.output_missing_csv}")

    if missing:
        print(f"\nFAIL: {len(missing)}/{total_frames} frame(s) missing ({len(missing) / total_frames:.1%}).")
        preview = missing[:20]
        for m in preview:
            print(f"  MISSING: video_id={m['video_id']} -> {m['expected_path']}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more"
                  + (" (see --output-missing-csv for the full list)" if not args.output_missing_csv else ""))
        sys.exit(1)

    print(f"\nPASS: all {total_frames} frame(s) found under {args.frames_root}.")


if __name__ == "__main__":
    main()

