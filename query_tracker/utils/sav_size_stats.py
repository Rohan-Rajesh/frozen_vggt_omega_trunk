"""
Standalone diagnostic: reports mask-size distribution (small/medium/large,
using SA-V's own bucket thresholds -- "small": area < 32^2, "medium":
32^2 <= area < 96^2, "large": area >= 96^2, see SA-V's own docs) directly
from a CONVERTED YTVIS-style annotations.json's RLE segmentations, for
cases where the original raw SA-V per-video JSONs (which carry this as a
precomputed masklet_size_bucket field) are no longer available.

WHY THIS MATTERS
-----------------------------------------------------------------------
If a training run's mask-branch IoU plateaus well below what was achieved
on another dataset (e.g. YTVIS) despite confirmed-correct annotations, one
real, structural (not a setup bug) explanation is that SA-V's objects are
frequently smaller/thinner than YTVIS's typically larger, more centrally-
framed subjects -- SA-V was built specifically to stress-test SAM 2 on hard
tracking cases (small/occluded/fast objects), unlike YTVIS's more general-
purpose object categories. A heavy skew toward "small" in this breakdown
is direct, checkable evidence for that hypothesis, distinguishing "this
dataset is intrinsically harder" from "something is still broken."

HOW THIS DIFFERS FROM THE RAW-SA-V VERSION
-----------------------------------------------------------------------
convert_sav_to_ytvis.py's output never carries masklet_size_bucket/
masklet_size_rel/masklet_visibility_changes (not needed for training), so
if the original raw SA-V JSONs are gone, those fields can't be read back
directly. Pixel AREA, however, is fully recoverable from the RLE
segmentations already in annotations.json -- SA-V's own size buckets are
literally defined by absolute pixel area thresholds, so this reconstructs
the same small/medium/large classification from first principles via
pycocotools.mask.area (no full mask decode needed, just the RLE's run-
length-encoded pixel count -- fast even across millions of masks).
masklet_visibility_changes is NOT reconstructed here (would require
per-frame visibility inference across each track, out of scope for a
quick diagnostic) -- only size stats.

Usage:
    python -m query_tracker.utils.sav_size_stats \
        --annotations-path /path/to/annotations.json \
        [--sample-frames-per-track 5]
"""

import argparse
import json
from collections import Counter

from pycocotools import mask as mask_util


def _bucket_for_area(area_px: float) -> str:
    if area_px < 32 ** 2:
        return "small"
    if area_px < 96 ** 2:
        return "medium"
    return "large"


def _rle_area(segm, height: int, width: int) -> float | None:
    """Returns pixel area for one frame's segmentation (RLE dict or polygon
    list), or None if empty/absent -- mirrors ytvis_dataloader._decode_
    segmentation's format handling, but computes area directly via
    pycocotools (no full mask array needed)."""
    if segm is None or segm == []:
        return None
    if isinstance(segm, dict):
        rle = segm
        if isinstance(rle["counts"], list):
            rle = mask_util.frPyObjects(rle, height, width)
        return float(mask_util.area(rle))
    polys = [p for p in segm if len(p) >= 6 and len(p) % 2 == 0]
    if not polys:
        return None
    rles = mask_util.frPyObjects(polys, height, width)
    return float(mask_util.area(mask_util.merge(rles)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a converted YTVIS-style annotations.json.")
    parser.add_argument(
        "--sample-frames-per-track", type=int, default=5,
        help="Average area over up to this many evenly-spaced observed (non-empty) frames per "
             "track (5 default), rather than every frame -- keeps this fast on large datasets "
             "while still giving a representative per-object size.",
    )
    args = parser.parse_args()

    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    videos_by_id = {v["id"]: v for v in data["videos"]}

    bucket_counts = Counter()
    size_rel_values = []
    num_objects = 0
    num_empty_objects = 0

    for ann in data["annotations"]:
        video = videos_by_id.get(ann["video_id"])
        if video is None:
            continue
        height, width = video["height"], video["width"]
        resolution = height * width

        segmentations = ann["segmentations"]
        non_empty_indices = [i for i, s in enumerate(segmentations) if s not in (None, [])]
        if not non_empty_indices:
            num_empty_objects += 1
            continue

        if len(non_empty_indices) > args.sample_frames_per_track:
            step = len(non_empty_indices) / args.sample_frames_per_track
            sampled = [non_empty_indices[int(i * step)] for i in range(args.sample_frames_per_track)]
        else:
            sampled = non_empty_indices

        areas = [_rle_area(segmentations[i], height, width) for i in sampled]
        areas = [a for a in areas if a is not None and a > 0]
        if not areas:
            num_empty_objects += 1
            continue

        avg_area = sum(areas) / len(areas)
        bucket_counts[_bucket_for_area(avg_area)] += 1
        size_rel_values.append(avg_area / resolution)
        num_objects += 1

    print(f"\nScanned {num_objects} object(s) with visible mask area "
          f"({num_empty_objects} object(s) had no non-empty frames, skipped)\n")

    print("=== mask size_bucket distribution (reconstructed from RLE area) ===")
    total = sum(bucket_counts.values())
    for bucket in ("small", "medium", "large"):
        count = bucket_counts.get(bucket, 0)
        pct = 100 * count / total if total else 0.0
        print(f"  {bucket:8s}: {count:6d}  ({pct:5.1f}%)")

    if size_rel_values:
        size_rel_values.sort()
        n = len(size_rel_values)
        print(f"\n=== mask area / video resolution ===")
        print(f"  min={size_rel_values[0]:.5f}  "
              f"p25={size_rel_values[n // 4]:.5f}  "
              f"median={size_rel_values[n // 2]:.5f}  "
              f"p75={size_rel_values[3 * n // 4]:.5f}  "
              f"max={size_rel_values[-1]:.5f}")

    print(
        "\nFor reference: YTVIS's typical subjects (animals, vehicles) are usually large/"
        "centrally-framed -- a heavy skew toward \"small\" here is direct evidence that this "
        "dataset is a structurally harder mask-regression target, not that something is broken."
    )


if __name__ == "__main__":
    main()

