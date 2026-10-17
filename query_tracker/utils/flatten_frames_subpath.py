"""
Standalone helper: flattens a --frames-subpath-style pipeline layout (frames
nested inside each batch, e.g. batch_xxx/output/curation_frames/frames/
<video>/frame_*.jpg -- see build_annotations.py's module docstring) into
ONE flat frames directory (one subfolder per video, no batch nesting), via
symlinks.

Why this is needed: merge_datasets.py's --frames-roots expects each input
to ALREADY be a flat frames directory (one subfolder per video) -- if your
dataset instead uses --frames-subpath (frames nested per-batch, not in one
shared flat root), there is no flat directory to point merge_datasets.py
at until you build one. This script builds that flat directory.

If you only need build_dataset.py/build_annotations.py themselves to work
with a --frames-subpath layout, you do NOT need this script at all -- both
already support --frames-subpath directly, with no flattening step. Use
this script specifically when a SEPARATE tool (e.g. merge_datasets.py, or
anything else expecting one flat frames/ directory) needs a flat root built
from a --frames-subpath-style dataset.

REFUSES if the same video name appears under more than one batch -- a
silent overwrite there would make one batch's frames invisible with no
error.

Usage:
    python -m query_tracker.utils.flatten_frames_subpath \
        --root /data/pipeline_batches \
        --frames-subpath output/curation_frames/frames \
        --output /data/flat_frames
"""

import argparse
from collections import defaultdict
from pathlib import Path


def find_video_dirs(root: Path, frames_subpath: str) -> dict[str, Path]:
    """Returns {video_name: real_frames_dir} for every video found under
    any batch_*/<frames_subpath>/<video>/ beneath root."""
    video_dirs: dict[str, list[Path]] = defaultdict(list)
    batch_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("batch_"))
    if not batch_dirs:
        raise ValueError(f"No batch_* subdirectories found in {root}")

    for batch_dir in batch_dirs:
        batch_frames_root = batch_dir / frames_subpath
        if not batch_frames_root.is_dir():
            continue
        for video_dir in sorted(batch_frames_root.iterdir()):
            if video_dir.is_dir():
                video_dirs[video_dir.name].append(video_dir)

    collisions = {name: dirs for name, dirs in video_dirs.items() if len(dirs) > 1}
    if collisions:
        lines = "\n".join(f"  {name}: {[str(d) for d in dirs]}" for name, dirs in collisions.items())
        raise ValueError(
            f"{len(collisions)} video name(s) exist under more than one batch -- refusing to "
            f"flatten, since symlinking would silently make one batch's frames invisible with "
            f"no error:\n{lines}"
        )

    return {name: dirs[0] for name, dirs in video_dirs.items()}


def flatten(root: Path, frames_subpath: str, output: Path) -> int:
    video_dirs = find_video_dirs(root, frames_subpath)
    output.mkdir(parents=True, exist_ok=True)

    num_linked = 0
    for name, src in sorted(video_dirs.items()):
        dst = output / name
        if dst.exists() or dst.is_symlink():
            continue
        dst.symlink_to(src.resolve())
        num_linked += 1
    return num_linked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Root folder containing batch_* subdirectories")
    parser.add_argument(
        "--frames-subpath", required=True,
        help="Relative path from each batch dir to its frames (e.g. \"output/curation_frames/frames\"), "
             "same meaning as build_annotations.py's --frames-subpath.",
    )
    parser.add_argument("--output", required=True, help="Flat output directory to create (one subfolder per video)")
    args = parser.parse_args()

    num_linked = flatten(Path(args.root), args.frames_subpath, Path(args.output))
    print(f"Linked {num_linked} video(s) into {args.output}/")


if __name__ == "__main__":
    main()

