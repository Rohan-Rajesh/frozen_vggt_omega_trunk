"""
Standalone manifest-builder: scans an export_mvsam3d.py output root and
writes a JSON list of per-object job specs, one entry per
video_<id>/object_<idx>/ directory found, in the shape MV-SAM3D's own
batch-reconstruction driver expects:

    [
      {
        "video_name": "video_34",
        "obj_id": "1",
        "image_dir": "/abs/path/to/mvsam3d_root/video_34/object_1/images",
        "mask_dir": "/abs/path/to/mvsam3d_root/video_34/object_1/object_1",
        "object_name": "object_1",
        "output": "/abs/path/to/recon_output_root/video_34_object_1"
      },
      ...
    ]

Does not touch export_mvsam3d.py's output in any way -- read-only scan.

Usage:
    python -m query_tracker.utils.build_mvsam3d_manifest \
        --mvsam3d-root /path/to/mvsam3d_out \
        --recon-output-root /path/to/mvsam3d_recon_out \
        --manifest-path /path/to/manifest.json

--mvsam3d-root is export_mvsam3d.py's own --output-dir (containing
video_<id>/object_<idx>/{images,object_<idx>}/ -- see that script's module
docstring, "THIS SCRIPT'S OUTPUT LAYOUT"). --recon-output-root is a
SEPARATE directory for MV-SAM3D's own reconstruction outputs (not written
by this script, nor by export_mvsam3d.py) -- each entry's "output" is
<recon-output-root>/<video_name>_<object_name>, created fresh per object,
not shared across objects/videos. All paths in the manifest are resolved to
absolute paths regardless of what's passed on the command line.
"""

import argparse
import json
import os
import re

_VIDEO_DIR_RE = re.compile(r"^video_(.+)$")
_OBJECT_DIR_RE = re.compile(r"^object_(.+)$")


def _find_object_entries(mvsam3d_root: str, recon_output_root: str) -> list[dict]:
    """Scans mvsam3d_root for video_*/object_*/ directories (export_mvsam3d.py's
    own output layout) and returns one manifest entry per object found, sorted
    by (video_name, obj_id) for a deterministic, reviewable manifest. Skips
    (with a printed warning) any object_* directory missing its images/ or
    its own-named mask subdirectory -- a partial/corrupted export shouldn't
    silently produce a manifest entry MV-SAM3D would just fail on anyway."""
    entries = []
    for video_name in sorted(os.listdir(mvsam3d_root)):
        video_match = _VIDEO_DIR_RE.match(video_name)
        video_dir = os.path.join(mvsam3d_root, video_name)
        if not video_match or not os.path.isdir(video_dir):
            continue

        for object_name in sorted(os.listdir(video_dir)):
            object_match = _OBJECT_DIR_RE.match(object_name)
            object_dir = os.path.join(video_dir, object_name)
            if not object_match or not os.path.isdir(object_dir):
                continue

            obj_id = object_match.group(1)
            image_dir = os.path.join(object_dir, "images")
            mask_dir = os.path.join(object_dir, object_name)

            if not os.path.isdir(image_dir) or not os.path.isdir(mask_dir):
                print(
                    f"  WARNING: skipping {video_name}/{object_name} -- missing "
                    f"images/ or {object_name}/ subdirectory (incomplete export?)"
                )
                continue

            entries.append({
                "video_name": video_name,
                "obj_id": obj_id,
                "image_dir": os.path.abspath(image_dir),
                "mask_dir": os.path.abspath(mask_dir),
                "object_name": object_name,
                "output": os.path.abspath(
                    os.path.join(recon_output_root, f"{video_name}_{object_name}")
                ),
            })

    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mvsam3d-root", required=True,
        help="export_mvsam3d.py's --output-dir (containing video_<id>/object_<idx>/ "
             "subdirectories).",
    )
    parser.add_argument(
        "--recon-output-root", required=True,
        help="Separate directory for MV-SAM3D's own reconstruction outputs -- each "
             "manifest entry's \"output\" is <recon-output-root>/<video_name>_<object_name>. "
             "Not created by this script.",
    )
    parser.add_argument(
        "--manifest-path", required=True,
        help="Where to write the resulting JSON manifest (e.g. ./manifest.json).",
    )
    args = parser.parse_args()

    entries = _find_object_entries(args.mvsam3d_root, args.recon_output_root)

    os.makedirs(os.path.dirname(os.path.abspath(args.manifest_path)) or ".", exist_ok=True)
    with open(args.manifest_path, "w") as f:
        json.dump(entries, f, indent=2)

    print(f"Wrote {len(entries)} object entries to {args.manifest_path}")


if __name__ == "__main__":
    main()

