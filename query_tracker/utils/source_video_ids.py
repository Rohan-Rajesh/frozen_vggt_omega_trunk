"""
Write the merged video_ids belonging to one source, for --video-ids.

WHY THIS IS NEEDED
---------------------------------------------------------------------
merge_datasets.py renumbers video_id sequentially across its inputs, so a
merged cache's video_id says nothing about which pipeline a track came
from. The one field that survives the merge untouched is "file_names":
merge_datasets.py rewrites only id fields, so each merged video still
carries its original video DIRECTORY NAME. That name is the join key back
to a per-source annotations.json.

This matters because the two pipelines feeding this repo apply different
accept standards -- measured 65.2% accept over 4522 gated rows (Nymeria)
vs 27.9% over 2886 (synthetic), with inverted rejection mechanisms
(86%/14% judge_rejected vs 10%/90%). Training on the union means part of
the label is "which pipeline produced this", which no box, appearance or
depth feature can reveal. Restricting to one source tests that directly.

Prefer --label-mode single-source when the cache was built AFTER
build_track_cache.py started recording per-track "sources". This exists
for caches built before that, where video_id is the only provenance
available -- it avoids a GPU cache rebuild just to run the experiment.

Usage:
    python -m query_tracker.utils.source_video_ids \
        --merged .../nymeria_blender/train/annotations.json \
        --source .../nymeria/train/annotations.json \
        --out ./nymeria_train_ids.txt
"""

import argparse
import json


def video_dir_names(annotations_path: str) -> set[str]:
    """The set of video DIRECTORY names in an annotations.json.

    file_names entries are "<video_dir>/<frame file>", so the first path
    component identifies the video independently of how ids were assigned.
    """
    with open(annotations_path) as f:
        data = json.load(f)
    return {v["file_names"][0].split("/")[0] for v in data["videos"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--merged", required=True,
                   help="The MERGED annotations.json the cache was built from.")
    p.add_argument("--source", required=True,
                   help="One source's own annotations.json, naming the videos to keep.")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.merged) as f:
        merged = json.load(f)
    want = video_dir_names(args.source)

    ids = sorted(v["id"] for v in merged["videos"]
                 if v["file_names"][0].split("/")[0] in want)

    if not ids:
        raise SystemExit(
            f"No merged video matched any of the {len(want)} source video "
            f"names. The two files describe disjoint video sets -- check that "
            f"--merged is the root the cache was built from and --source is "
            f"the same split (train vs valid).")

    with open(args.out, "w") as f:
        f.write("\n".join(str(i) for i in ids) + "\n")

    print(f"merged videos:      {len(merged['videos'])}")
    print(f"source videos:      {len(want)}")
    print(f"matched merged ids: {len(ids)}  -> {args.out}")
    if len(ids) < len(want):
        # Not an error: the merged root is built by build_dataset.py, which
        # applies its own positive/negative video gate, so a source video
        # can legitimately be absent from the merge.
        print(f"  NOTE: {len(want) - len(ids)} source video(s) are not in the "
              f"merged set (expected -- build_dataset.py gates videos).")


if __name__ == "__main__":
    main()

