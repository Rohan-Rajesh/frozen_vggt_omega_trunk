"""
Build a dataset folder compatible with build_annotations.py by selecting
videos according to a positive/negative ratio across one or more pipeline roots.

Usage:
    python3 utils/build_dataset.py \
        --roots /data/run1 /data/run2 \
        --objects-jsonl /data/results/objects.jsonl \
        --frames-root /data/curation_frames \
        --max-videos 200 \
        --positive-ratio 0.8 \
        --output /data/dataset_v1 \
        [--count-rejected-as-positive] \
        [--ignore-json /data/test.json] \
        [--filter-json /data/train.json] \
        [--seed 42]

    # Or, when frames live INSIDE each batch instead of a separate shared root:
    python3 utils/build_dataset.py \
        --roots /data/run2 \
        --objects-jsonl /data/results/objects.jsonl \
        --frames-subpath output/curation_frames/frames \
        --output /data/dataset_v2

Exactly one of --frames-root/--frames-subpath must be passed:
  --frames-root: a FLAT directory with one subfolder per video (e.g.
    <frames-root>/<video>/frame_*.jpg), shared across every batch/root --
    NOT nested inside batch_*/output/ (seen in some real pipeline runs,
    where step1_frames/ no longer exists at all).
  --frames-subpath: frames live INSIDE each batch at a fixed relative path
    (e.g. "output/curation_frames/frames" for batch_xxx/output/
    curation_frames/frames/<video>/frame_*.jpg -- a different real pipeline
    layout seen in practice), resolved per-batch as
    batch_dir/<frames-subpath>/<video>.
Either way, this script only checks a video has frames there (to skip a
video with none); it does NOT symlink frames into --output, since
build_annotations.py is pointed at the same --frames-root/--frames-subpath
directly, not at anything inside the dataset root.

Output folder structure (symlink-based, ready for build_annotations.py):
    output/
      batch_r0_001/
        output/
          step2_tracking/fwd_refined_masks/{video} -> symlink
          vipe_poses/{video} -> symlink
      batch_r1_001/
        ...

Positive gate (per video), sourced ENTIRELY from --objects-jsonl (see
objects_jsonl.py's module docstring for the per-object accept/reject
classification -- this REPLACES the old final_3d_assets/*.glb +
step4.5_completeness/json/results.json gate entirely, matching
build_annotations.py):
  - Default: positive = video has >=1 CATEGORY_RECONSTRUCTABLE (judge_accepted)
    object. A video with only CATEGORY_REJECTED objects (or none at all) is
    negative -- same semantics as the old GLB/results.json gate had for
    "accepted" objects.
  - --count-rejected-as-positive: positive = video has >=1
    CATEGORY_RECONSTRUCTABLE *or* >=1 CATEGORY_REJECTED object. Use this if
    you also want videos whose only usable objects are rejected-but-valid-
    mask negatives to count toward --positive-ratio sampling (they still
    carry real per-object training signal via build_annotations.py's 3-way
    split, even though the VIDEO itself has no accepted object).
"""

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from query_tracker.utils.objects_jsonl import CATEGORY_RECONSTRUCTABLE, CATEGORY_REJECTED, load_objects_jsonl, object_category


@dataclass
class VideoInfo:
    seq_name: str
    batch_key: str        # e.g. "batch_r0_001" — output dir name
    batch_output_dir: Path  # original batch's output/ dir
    batch_id: str          # ORIGINAL batch_XXX suffix (e.g. "001") -- the objects.jsonl join
                            # key, distinct from batch_key once renamed/root-prefixed for output
    is_positive: bool
    n_reconstructable_objects: int = 0
    n_rejected_objects: int = 0


def load_seq_names(json_path: Path) -> set[str]:
    with open(json_path) as f:
        data = json.load(f)
    videos = data.get("videos", []) if isinstance(data, dict) else []
    return {Path(v["file_names"][0]).parts[0] for v in videos if v.get("file_names")}


def load_ignore_set(ignore_json: Path) -> set[str]:
    return load_seq_names(ignore_json)


def count_objects_by_category(
    batch_id: str, seq_name: str, object_names: list[str],
    objects_jsonl_rows: dict[tuple[str, str, int], dict],
) -> tuple[int, int]:
    """Returns (n_reconstructable, n_rejected) for this video, using the
    same objects.jsonl-derived per-object classification as
    build_annotations.py (see objects_jsonl.object_category)."""
    n_reconstructable = n_rejected = 0
    for obj_idx in range(len(object_names)):
        row = objects_jsonl_rows.get((batch_id, seq_name, obj_idx))
        category_id = object_category(row)
        if category_id == CATEGORY_RECONSTRUCTABLE:
            n_reconstructable += 1
        elif category_id == CATEGORY_REJECTED:
            n_rejected += 1
    return n_reconstructable, n_rejected


def scan_root(
    root: Path, root_idx: int, objects_jsonl_rows: dict[tuple[str, str, int], dict],
    count_rejected_as_positive: bool, frames_root: Path | None, frames_subpath: str | None,
) -> list[VideoInfo]:
    videos = []
    batch_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("batch_"))
    if not batch_dirs:
        print(f"  [WARN] No batch_* dirs found in {root}")
        return videos

    for batch_dir in batch_dirs:
        # objects.jsonl's "batch_id" is the batch_XXX directory's suffix
        # (e.g. "000" for batch_000) -- matches build_annotations.py.
        batch_id = batch_dir.name[len("batch_"):]
        batch_key = f"batch_r{root_idx}_{batch_id}"
        output_dir = batch_dir / "output"
        tracking_root = output_dir / "step2_tracking" / "fwd_refined_masks"
        batch_frames_root = frames_root if frames_root is not None else batch_dir / frames_subpath

        if not tracking_root.exists():
            continue

        # Video membership is driven by tracking output (still per-batch),
        # NOT by frames_root/frames_subpath -- see module docstring.
        for video_dir in sorted(tracking_root.iterdir()):
            if not video_dir.is_dir():
                continue
            seq_name = video_dir.name

            obj_file = tracking_root / seq_name / f"{seq_name}_objects.json"
            rle_file = tracking_root / seq_name / f"{seq_name}_rle.json"
            if not obj_file.exists() or not rle_file.exists():
                continue

            if not (batch_frames_root / seq_name).exists():
                continue

            # Poses are NOT required -- see build_annotations.py's module
            # docstring, "Pose data": "poses" is informational-only metadata,
            # never read by ytvis_dataloader.py/criterion.py/train.py. A
            # dataset with no vipe_poses/ at all (e.g. a synthetic/Blender
            # pipeline with no camera-pose estimation step) still produces
            # fully usable training data.

            with open(obj_file) as f:
                object_names = json.load(f)["objects"]

            n_reconstructable, n_rejected = count_objects_by_category(
                batch_id, seq_name, object_names, objects_jsonl_rows,
            )
            is_positive = n_reconstructable > 0 or (count_rejected_as_positive and n_rejected > 0)

            videos.append(VideoInfo(
                seq_name=seq_name,
                batch_key=batch_key,
                batch_output_dir=output_dir,
                batch_id=batch_id,
                is_positive=is_positive,
                n_reconstructable_objects=n_reconstructable,
                n_rejected_objects=n_rejected,
            ))

    return videos


def symlink(src: Path, dst: Path) -> None:
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src.resolve())


def create_output_batch(
    batch_key: str, videos: list[VideoInfo], output_root: Path, frames_subpath: str | None = None,
) -> None:
    # With --frames-root (one flat directory shared across every batch/
    # video, see module docstring), frames are NOT symlinked here --
    # build_annotations.py is pointed at that original directory directly
    # via its own --frames-root flag.
    #
    # With --frames-subpath, frames live INSIDE each original batch's
    # output/ dir -- but build_annotations.py, when given THIS script's
    # reconstructed output as its root, iterates THESE reconstructed
    # batch_key dirs, not the original batch dirs. --frames-subpath would
    # resolve against this reconstructed dir and find nothing unless the
    # frames subpath is ALSO symlinked in here, per video, the same way
    # step2_tracking/vipe_poses already are below.
    src = videos[0].batch_output_dir
    batch_dir = output_root / batch_key
    dst = batch_dir / "output"

    tracking_dst = dst / "step2_tracking" / "fwd_refined_masks"
    tracking_dst.mkdir(parents=True, exist_ok=True)

    poses_dst = dst / "vipe_poses"
    poses_dst.mkdir(parents=True, exist_ok=True)

    if frames_subpath is not None:
        # frames_subpath is relative to the batch dir (one level up from
        # "output/"), e.g. "output/curation_frames/frames" -- matches how
        # build_annotations.py/scan_root resolve it (batch_dir/frames_subpath).
        frames_dst = batch_dir / frames_subpath
        frames_dst.mkdir(parents=True, exist_ok=True)
        frames_src_root = src.parent / frames_subpath  # src is batch_dir/"output"

    for v in videos:
        symlink(src / "step2_tracking" / "fwd_refined_masks" / v.seq_name, tracking_dst / v.seq_name)
        # vipe_poses is optional (see build_annotations.py's "Pose data" --
        # never read by the actual training path) -- only symlink it if the
        # source actually has it, rather than creating a dangling symlink
        # for a dataset (e.g. synthetic/Blender) with no poses at all.
        video_poses_src = src / "vipe_poses" / v.seq_name
        if video_poses_src.exists():
            symlink(video_poses_src, poses_dst / v.seq_name)
        if frames_subpath is not None:
            symlink(frames_src_root / v.seq_name, frames_dst / v.seq_name)

    # batch_key (e.g. "batch_r0_001") is NOT the same string as the ORIGINAL
    # batch_id (e.g. "001") that objects.jsonl is keyed by -- batch_key gets
    # a root-index prefix to stay collision-free across multiple --roots.
    # Every video sharing one batch_key necessarily came from the same
    # original batch (batch_key is derived FROM batch_id, 1:1), so writing
    # this once per output batch is safe. build_annotations.py reads this
    # file (falling back to stripping "batch_" from the dir name if it's
    # absent, for a hand-built dataset root with no build_dataset.py step).
    (batch_dir / ".batch_id").write_text(videos[0].batch_id)


def build_dataset(
    roots: list[Path],
    output: Path,
    objects_jsonl_path: Path,
    ignore_json: Path | None,
    filter_json: Path | None,
    seed: int,
    frames_root: Path | None = None,
    frames_subpath: str | None = None,
    max_videos: int | None = None,
    positive_ratio: float | None = None,
    count_rejected_as_positive: bool = False,
) -> None:
    """Exactly one of frames_root/frames_subpath must be set (see main()'s
    argparse for the mutual-exclusivity check -- not re-validated here).
    See scan_root/module docstring for what each means."""
    rng = random.Random(seed)

    objects_jsonl_rows = load_objects_jsonl(objects_jsonl_path)
    print(f"Loaded {len(objects_jsonl_rows)} rows from {objects_jsonl_path}")
    if frames_root is not None:
        print(f"Using frames from: {frames_root}")
    else:
        print(f"Using per-batch frames subpath: <batch_dir>/{frames_subpath}")

    ignore_set: set[str] = set()
    if ignore_json is not None:
        ignore_set = load_ignore_set(ignore_json)
        print(f"Ignore list: {len(ignore_set)} sequences from {ignore_json.name}")

    filter_set: set[str] | None = None
    if filter_json is not None:
        filter_set = load_seq_names(filter_json)
        print(f"Filter list: {len(filter_set)} sequences from {filter_json.name}")

    print("\nScanning roots...")
    all_videos: list[VideoInfo] = []
    for i, root in enumerate(roots):
        found = scan_root(root, i, objects_jsonl_rows, count_rejected_as_positive, frames_root, frames_subpath)
        n_pos = sum(v.is_positive for v in found)
        print(f"  root {i} ({root.name}): {len(found)} videos ({n_pos} positive, {len(found)-n_pos} negative)")
        all_videos.extend(found)

    all_videos = [v for v in all_videos if v.seq_name not in ignore_set]
    if filter_set is not None:
        all_videos = [v for v in all_videos if v.seq_name in filter_set]
        print(f"After JSON filter: {len(all_videos)} videos")
    positives = [v for v in all_videos if v.is_positive]
    negatives = [v for v in all_videos if not v.is_positive]
    print(f"\nAfter filtering: {len(positives)} positive, {len(negatives)} negative available")

    if positive_ratio is None and max_videos is None:
        # Take everything at natural ratio
        selected = list(all_videos)
        rng.shuffle(selected)
        n_positive = len(positives)
        n_negative = len(negatives)
    else:
        ratio = positive_ratio if positive_ratio is not None else len(positives) / max(len(all_videos), 1)
        total = max_videos if max_videos is not None else len(all_videos)

        n_positive = round(total * ratio)
        n_negative = total - n_positive

        if len(positives) < n_positive:
            print(f"[WARN] Only {len(positives)} positives available, wanted {n_positive} — using all")
            n_positive = len(positives)
            n_negative = min(n_negative, total - n_positive)

        if len(negatives) < n_negative:
            print(f"[WARN] Only {len(negatives)} negatives available, wanted {n_negative} — using all")
            n_negative = len(negatives)

        selected = rng.sample(positives, n_positive) + rng.sample(negatives, n_negative)
        rng.shuffle(selected)

    print(f"Selected: {n_positive} positive + {n_negative} negative = {len(selected)} total")

    by_batch: dict[str, list[VideoInfo]] = defaultdict(list)
    for v in selected:
        by_batch[v.batch_key].append(v)

    output.mkdir(parents=True, exist_ok=True)
    print("\nBuilding output structure...")
    for batch_key, batch_videos in sorted(by_batch.items()):
        n_pos = sum(v.is_positive for v in batch_videos)
        print(f"  {batch_key}: {len(batch_videos)} videos ({n_pos} pos, {len(batch_videos)-n_pos} neg)")
        create_output_batch(batch_key, batch_videos, output, frames_subpath)

    total_pos_videos = sum(1 for v in selected if v.is_positive)
    total_reconstructable_objects = sum(v.n_reconstructable_objects for v in selected)
    total_rejected_objects = sum(v.n_rejected_objects for v in selected)
    print(f"\n=== Dataset Summary ===")
    print(f"Videos  : {len(selected)} total ({total_pos_videos} positive, {len(selected) - total_pos_videos} negative)")
    print(
        f"Objects : {total_reconstructable_objects} reconstructable + "
        f"{total_rejected_objects} rejected (valid mask) across all selected videos"
    )
    print(f"\nDone -> {output}")
    frames_flag = f"--frames-root {frames_root}" if frames_root is not None else f"--frames-subpath {frames_subpath}"
    print(
        f"Next: python3 utils/build_annotations.py {output} <annotations_dir> "
        f"--objects-jsonl {objects_jsonl_path} {frames_flag}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a dataset folder (symlink-based) compatible with build_annotations.py"
    )
    parser.add_argument("--roots", nargs="+", required=True,
                        help="Pipeline root folders, each containing batch_xxx subdirs")
    parser.add_argument("--objects-jsonl", required=True,
                        help="Path to the pipeline's objects.jsonl -- sole source of truth for "
                             "the per-video positive/negative gate, matching build_annotations.py.")
    parser.add_argument(
        "--frames-root", default=None,
        help="Flat directory containing one subfolder per video (e.g. "
             "<frames-root>/<video>/frame_*.jpg), shared across every batch -- NOT nested "
             "inside batch_*/output/. Used only to check a video has frames at all; frames "
             "are NOT symlinked into --output (see module docstring). Mutually exclusive "
             "with --frames-subpath.",
    )
    parser.add_argument(
        "--frames-subpath", default=None,
        help="Use this instead of --frames-root when frames live INSIDE each batch (e.g. "
             "\"output/curation_frames/frames\"), resolved per-batch as "
             "batch_dir/<frames-subpath>/<video>. Mutually exclusive with --frames-root.",
    )
    parser.add_argument("--max-videos", type=int, default=None,
                        help="Total number of videos to include (default: all available)")
    parser.add_argument("--positive-ratio", type=float, default=None,
                        help="Fraction of videos that should be positive (default: natural ratio)")
    parser.add_argument("--output", required=True,
                        help="Output dataset folder (structured for build_annotations.py)")
    parser.add_argument(
        "--count-rejected-as-positive", action="store_true",
        help="By default a video counts as positive only if it has >=1 judge_accepted "
             "(CATEGORY_RECONSTRUCTABLE) object -- a video with only rejected-but-valid-mask "
             "objects is negative. Pass this flag to ALSO count a rejected-only video as "
             "positive for --positive-ratio sampling.",
    )
    parser.add_argument("--ignore-json", default=None,
                        help="YTVIS-format JSON with sequences to exclude (e.g. test set)")
    parser.add_argument("--filter-json", default=None,
                        help="YTVIS-format JSON — only include videos present in this file")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    if args.positive_ratio is not None and not 0.0 <= args.positive_ratio <= 1.0:
        parser.error("--positive-ratio must be between 0.0 and 1.0")

    if (args.frames_root is None) == (args.frames_subpath is None):
        parser.error("Exactly one of --frames-root or --frames-subpath must be set.")

    build_dataset(
        roots=[Path(r) for r in args.roots],
        output=Path(args.output),
        objects_jsonl_path=Path(args.objects_jsonl),
        frames_root=Path(args.frames_root) if args.frames_root else None,
        frames_subpath=args.frames_subpath,
        ignore_json=Path(args.ignore_json) if args.ignore_json else None,
        filter_json=Path(args.filter_json) if args.filter_json else None,
        seed=args.seed,
        max_videos=args.max_videos,
        positive_ratio=args.positive_ratio,
        count_rejected_as_positive=args.count_rejected_as_positive,
    )


if __name__ == "__main__":
    main()

