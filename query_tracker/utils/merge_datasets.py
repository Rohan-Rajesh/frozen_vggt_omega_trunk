"""
Standalone helper: merges two or more already-built datasets (each an
all_annotations.json from build_annotations.py + a flat frames directory,
see that script's module docstring) into ONE coherent dataset -- a single
annotations.json + a single flat frames directory -- ready for
YTVISDataset/build_dataloader, which only accept ONE json_file + ONE
image_root.

Why this is needed: build_dataset.py/build_annotations.py already merge
MULTIPLE pipeline batch_* roots into one all_annotations.json in a single
run (see build_dataset.py's --roots), so if your two datasets' underlying
pipeline output (objects.jsonl, batches/, frames) were combined BEFORE
running build_dataset.py/build_annotations.py, you would already have one
annotations.json and don't need this script. Use this script specifically
when you instead ran build_dataset.py + build_annotations.py SEPARATELY for
each dataset (e.g. two different pipeline runs/objects.jsonl files you
don't want to merge upstream) and now have two independent
all_annotations.json + frames_root pairs to combine into one.

Does TWO things, both required since YTVISDataset takes a single json_file
+ a single image_root:

1. FRAMES: symlinks each video's frame subfolder from every input
   frames-root into one merged flat output frames/ directory (never copies
   frame data). REFUSES if the same video name exists under more than one
   input frames-root -- a silent overwrite there would make one source's
   frames invisible with no error.

2. ANNOTATIONS: concatenates every input all_annotations.json's "videos"
   and "annotations" lists into one, RE-INDEXING "id" fields to avoid
   collisions (each input file numbers video_id/annotation id from 0
   independently, so without re-indexing, the second file's video_id=0
   would collide with the first file's video_id=0). "categories" is
   deduped by id (CATEGORY_RECONSTRUCTABLE/CATEGORY_REJECTED, identical
   across every build_annotations.py output).

Usage:
    python -m query_tracker.utils.merge_datasets \
        --annotations /data/dataset_a/annotations/all_annotations.json \
                       /data/dataset_b/annotations/all_annotations.json \
        --frames-roots /data/dataset_a/frames /data/dataset_b/frames \
        --output /data/merged_dataset

    # Produces:
    #   /data/merged_dataset/all_annotations.json
    #   /data/merged_dataset/frames/<video>/... (symlinks)

--annotations and --frames-roots must be given in the SAME order (the i-th
annotations file's videos' frames must live under the i-th frames-root) --
this is NOT inferred automatically, since an annotations.json's own
file_names don't record which frames-root they came from.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def find_frame_collisions(frames_roots: list[Path]) -> dict[str, list[Path]]:
    """Returns {video_name: [every frames-root that has this video]} for
    every video name that appears under more than one frames-root."""
    roots_by_video: dict[str, list[Path]] = defaultdict(list)
    for root in frames_roots:
        for video_dir in root.iterdir():
            if video_dir.is_dir():
                roots_by_video[video_dir.name].append(root)
    return {name: roots for name, roots in roots_by_video.items() if len(roots) > 1}


def merge_frames(frames_roots: list[Path], output_frames: Path) -> int:
    collisions = find_frame_collisions(frames_roots)
    if collisions:
        lines = "\n".join(
            f"  {name}: {[str(r) for r in roots]}" for name, roots in collisions.items()
        )
        raise ValueError(
            f"{len(collisions)} video name(s) exist under more than one --frames-roots entry -- "
            f"refusing to merge, since symlinking would silently make one source's frames "
            f"invisible with no error:\n{lines}"
        )

    output_frames.mkdir(parents=True, exist_ok=True)
    num_linked = 0
    for root in frames_roots:
        for video_dir in sorted(root.iterdir()):
            if not video_dir.is_dir():
                continue
            dst = output_frames / video_dir.name
            if dst.exists() or dst.is_symlink():
                continue
            dst.symlink_to(video_dir.resolve())
            num_linked += 1
    return num_linked


def merge_annotations(annotation_paths: list[Path]) -> dict:
    merged_videos = []
    merged_annotations = []
    merged_categories: dict[int, dict] = {}

    next_video_id = 0
    next_ann_id = 0

    for path in annotation_paths:
        with open(path) as f:
            data = json.load(f)

        # Re-index this file's video_id/annotation id so they don't collide
        # with any other input file's own independently-numbered ids.
        video_id_remap: dict[int, int] = {}
        for video in data["videos"]:
            old_id = video["id"]
            new_id = next_video_id
            video_id_remap[old_id] = new_id
            next_video_id += 1
            merged_videos.append({**video, "id": new_id})

        for ann in data["annotations"]:
            new_ann = {**ann, "id": next_ann_id, "video_id": video_id_remap[ann["video_id"]]}
            next_ann_id += 1
            merged_annotations.append(new_ann)

        for cat in data.get("categories", []):
            merged_categories[cat["id"]] = cat

    return {
        "videos": merged_videos,
        "annotations": merged_annotations,
        "categories": sorted(merged_categories.values(), key=lambda c: c["id"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotations", nargs="+", required=True,
        help="Two or more all_annotations.json files to merge (from build_annotations.py).",
    )
    parser.add_argument(
        "--frames-roots", nargs="+", required=True,
        help="Flat frames directories, SAME ORDER as --annotations (the i-th annotations "
             "file's videos' frames live under the i-th frames-root).",
    )
    parser.add_argument(
        "--output", required=True,
        help="Output directory -- writes <output>/all_annotations.json and <output>/frames/.",
    )
    args = parser.parse_args()

    if len(args.annotations) < 2:
        parser.error("--annotations needs at least 2 files to merge")
    if len(args.frames_roots) != len(args.annotations):
        parser.error("--frames-roots must have the same number of entries as --annotations, in the same order")

    annotation_paths = [Path(p) for p in args.annotations]
    frames_roots = [Path(p) for p in args.frames_roots]
    for p in annotation_paths:
        if not p.is_file():
            parser.error(f"--annotations path does not exist: {p}")
    for p in frames_roots:
        if not p.is_dir():
            parser.error(f"--frames-roots path does not exist or is not a directory: {p}")

    # Check for frame-name collisions BEFORE writing anything to --output --
    # merge_frames also does this check internally, but running it here
    # first (and merging annotations only after it passes) avoids leaving a
    # misleading partial all_annotations.json behind if the frames side
    # fails after the annotations side already succeeded.
    collisions = find_frame_collisions(frames_roots)
    if collisions:
        lines = "\n".join(
            f"  {name}: {[str(r) for r in roots]}" for name, roots in collisions.items()
        )
        raise ValueError(
            f"{len(collisions)} video name(s) exist under more than one --frames-roots entry -- "
            f"refusing to merge, since symlinking would silently make one source's frames "
            f"invisible with no error:\n{lines}"
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    out_frames_dir = output / "frames"
    num_linked = merge_frames(frames_roots, out_frames_dir)
    print(f"Linked {num_linked} video(s) into {out_frames_dir}/")

    merged = merge_annotations(annotation_paths)
    out_annotations_path = output / "all_annotations.json"
    with open(out_annotations_path, "w") as f:
        json.dump(merged, f)
    print(
        f"Merged {len(annotation_paths)} annotation file(s): "
        f"{len(merged['videos'])} videos, {len(merged['annotations'])} annotations -> {out_annotations_path}"
    )


if __name__ == "__main__":
    main()

