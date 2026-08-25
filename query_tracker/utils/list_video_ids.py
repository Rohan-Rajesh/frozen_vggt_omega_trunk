"""
Standalone utility: reads a YTVIS-style annotations.json and writes every
video's string ID (e.g. "nymeria_xxx_xxx_xx") to a CSV file.

The JSON's "videos" entries only carry a numeric "id" plus a "file_names"
list of per-frame paths (see ytvis_dataloader.py's module docstring for the
full schema) -- there is no separate string-name field. Each video's frames
live under root/frames/<video_name>/frame_xxx.jpg, so the string ID is just
the first path component of file_names[0].

Usage:
    python -m query_tracker.list_video_ids \
        --annotations-path /path/to/test_root/annotations.json \
        --output-path video_ids.csv
"""

import argparse
import csv
import json
import posixpath


def video_name_from_file_names(file_names: list[str]) -> str:
    """file_names[0] looks like "nymeria_xxx_xxx_xx/frame_0000.jpg" --
    returns the first path component. Uses posixpath (not os.path) since
    these paths are stored with forward slashes in the JSON regardless of
    what OS wrote or reads it."""
    if not file_names:
        raise ValueError("video has an empty file_names list; cannot determine its name")
    normalized = file_names[0].replace("\\", "/")
    first_component = posixpath.normpath(normalized).split("/")[0]
    return first_component


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style annotations.json.")
    parser.add_argument("--output-path", default="video_ids.csv", help="Where to write the output CSV.")
    args = parser.parse_args()

    with open(args.annotations_path) as f:
        data = json.load(f)

    video_names = [video_name_from_file_names(video["file_names"]) for video in data["videos"]]

    with open(args.output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id"])
        for name in video_names:
            writer.writerow([name])

    print(f"Wrote {len(video_names)} video id(s) to {args.output_path}")


if __name__ == "__main__":
    main()

