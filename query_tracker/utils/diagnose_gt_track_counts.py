"""
Diagnostic: reports the distribution of SURVIVING GT tracks per video --
i.e. how many objects per video actually become training targets after
objects_jsonl.object_category()'s accept/reject gate (CATEGORY_
RECONSTRUCTABLE + CATEGORY_REJECTED; everything else excluded).

This is the number that should set CONFIG.model.num_queries, NOT the raw
object count in {video}_objects.json: the matcher only ever matches
min(num_queries, num_gts) tracks per clip (see consistent_matcher.py), so
any GT track beyond num_queries is SILENTLY unmatched -- it gets no box
supervision at all and the model never learns it. Too few query slots
truncates invisibly; too many worsens the no-object:real-class imbalance
that historically caused classifier collapse (see criterion.py's "NO
CLASSIFICATION LOSS" section). This script quantifies the first risk so
the tradeoff can be made on real numbers.

Note this counts tracks per VIDEO (the full pipeline video), which is an
UPPER BOUND on tracks per training CLIP -- a clip is a
CONFIG.data.num_frames-frame window, and ytvis_dataloader.py drops
instances that never appear in any sampled frame. So the per-clip
truncation rate is <= the per-video rate reported here.

Usage:
    python3 -m query_tracker.utils.diagnose_gt_track_counts /path/to/objects.jsonl [more.jsonl ...]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from query_tracker.utils.objects_jsonl import (
    CATEGORY_RECONSTRUCTABLE,
    CATEGORY_REJECTED,
    load_objects_jsonl,
    object_category,
)

_CANDIDATE_NUM_QUERIES = (4, 6, 8, 10, 12, 16, 20, 30)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("objects_jsonl", nargs="+", help="One or more objects.jsonl files")
    args = parser.parse_args()

    # (batch_id, video) -> counts of surviving tracks
    per_video_total: Counter = Counter()
    per_video_accepted: Counter = Counter()
    per_video_rejected: Counter = Counter()
    all_videos: set = set()

    for path in args.objects_jsonl:
        rows = load_objects_jsonl(Path(path))
        for (batch_id, video, _obj_id), row in rows.items():
            key = (path, batch_id, video)
            all_videos.add(key)
            category = object_category(row)
            if category == CATEGORY_RECONSTRUCTABLE:
                per_video_total[key] += 1
                per_video_accepted[key] += 1
            elif category == CATEGORY_REJECTED:
                per_video_total[key] += 1
                per_video_rejected[key] += 1

    num_videos = len(all_videos)
    if num_videos == 0:
        print("No videos found.")
        return

    counts = [per_video_total.get(key, 0) for key in all_videos]
    counts_sorted = sorted(counts)

    def pct(p: float) -> int:
        idx = min(int(p / 100.0 * len(counts_sorted)), len(counts_sorted) - 1)
        return counts_sorted[idx]

    total_tracks = sum(counts)
    print(f"videos: {num_videos}")
    print(f"surviving GT tracks total: {total_tracks}")
    print(f"  accepted (CATEGORY_RECONSTRUCTABLE): {sum(per_video_accepted.values())}")
    print(f"  rejected (CATEGORY_REJECTED):        {sum(per_video_rejected.values())}")
    print(f"mean tracks/video: {total_tracks / num_videos:.2f}")
    print(f"median: {pct(50)}   p75: {pct(75)}   p90: {pct(90)}   p95: {pct(95)}   p99: {pct(99)}   max: {counts_sorted[-1]}")
    print()

    print("-- distribution of surviving GT tracks per video --")
    histogram = Counter(counts)
    for n in sorted(histogram):
        bar = "#" * max(1, int(60 * histogram[n] / max(histogram.values())))
        print(f"  {n:3d} tracks: {histogram[n]:5d} videos  {bar}")
    print()

    print("-- truncation if num_queries were set to N --")
    print(f"  {'N':>4}  {'videos truncated':>17}  {'tracks lost':>12}  {'% tracks lost':>14}")
    for n in _CANDIDATE_NUM_QUERIES:
        truncated_videos = sum(1 for c in counts if c > n)
        lost_tracks = sum(max(0, c - n) for c in counts)
        print(
            f"  {n:>4}  {truncated_videos:>8d} ({truncated_videos/num_videos:>5.1%})  "
            f"{lost_tracks:>12d}  {lost_tracks/max(total_tracks,1):>13.1%}"
        )


if __name__ == "__main__":
    main()

