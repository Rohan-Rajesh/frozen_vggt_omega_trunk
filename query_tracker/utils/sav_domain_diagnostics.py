"""
Standalone diagnostic: reads raw SA-V per-video annotation JSONs (the SAME
files convert_sav_to_ytvis.py consumes -- run this BEFORE converting/
deleting them, since fields like video_environment and
masklet_visibility_changes aren't carried into the converted YTVIS-style
output) and reports everything needed to decide whether an indoor SA-V
subset is a viable, domain-matched Stage 1 pretraining source for a
Nymeria-target model, as an alternative to (a) using SA-V/YTVIS at large
(known domain-mismatched -- see the diffuse/textured false-positive
pattern found via dump_raw_masks.py on the full SA-V run) or (b) skipping
pretraining entirely and training only on a noisy custom-pipeline Nymeria
dataset.

WHAT THIS ANSWERS, AND WHY EACH SECTION MATTERS
-----------------------------------------------------------------------
1. Indoor/outdoor split size: is the indoor subset even large enough to be
   a viable Stage 1 dataset on its own (recall the full run used ~4500
   videos -- if indoor is a small fraction of 1000, scaling assumptions
   need to account for how many total videos you'd need to download to
   reach a comparable indoor-only count).

2. Indoor vs. outdoor object-size distribution (masklet_size_bucket/
   masklet_size_rel): the full-dataset scan (sav_size_stats.py) found
   62.5% "large", ruling out "objects are too small" as the plateau's
   cause OVERALL -- but that was never broken out by environment. If
   indoor and outdoor size distributions differ meaningfully, the earlier
   finding might not generalize to the indoor subset specifically.

3. Indoor vs. outdoor visibility-change frequency (masklet_
   visibility_changes): NOT recoverable from the converted annotations.json
   (this field doesn't survive conversion) -- this is the first
   opportunity this project has had to check it directly. High occlusion/
   reappearance churn stresses the tracking/matcher mechanism specifically
   (distinct from mask quality) and was flagged as a live, unruled-out
   hypothesis for the IoU plateau.

4. Indoor vs. outdoor masklet count per video (object density): more
   objects per clip generally makes matching/tracking harder (more
   candidates for the Hungarian matcher to confuse) -- if indoor scenes
   are systematically busier or sparser than outdoor, that's a real
   difficulty-profile difference worth knowing before committing compute.

5. manual vs. auto annotation availability by environment: confirms
   whether restricting to indoor + manual-only leaves enough data, since
   both filters compound (see convert_sav_to_ytvis.py's existing manual/
   auto fallback logic for the selection convention this mirrors).

Usage:
    python -m query_tracker.utils.sav_domain_diagnostics \
        --sav-annotations-root /path/to/1000_video_batch \
        [--masklet-type manual]
"""

import argparse
import glob
import json
import os
from collections import Counter


def _bucket_stats(buckets: list[str]) -> dict[str, float]:
    total = len(buckets)
    counts = Counter(buckets)
    return {b: 100 * counts.get(b, 0) / total if total else 0.0 for b in ("small", "medium", "large")}


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    values = sorted(values)
    n = len(values)
    return {
        "min": values[0],
        "p25": values[n // 4],
        "median": values[n // 2],
        "p75": values[3 * n // 4],
        "max": values[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sav-annotations-root", required=True,
        help="Directory containing raw SA-V per-video annotation JSONs (same directory "
             "convert_sav_to_ytvis.py reads -- run this BEFORE converting/deleting them).",
    )
    parser.add_argument(
        "--masklet-type", choices=["manual", "auto"], default="manual",
        help="Prefer manual masklets (default) or auto -- same selection/fallback logic as "
             "convert_sav_to_ytvis.py.",
    )
    parser.add_argument("--manual-suffix", default="_manual.json")
    parser.add_argument("--auto-suffix", default="_auto.json")
    args = parser.parse_args()

    preferred_suffix = args.manual_suffix if args.masklet_type == "manual" else args.auto_suffix
    fallback_suffix = args.auto_suffix if args.masklet_type == "manual" else args.manual_suffix

    preferred_paths = sorted(glob.glob(os.path.join(args.sav_annotations_root, f"*{preferred_suffix}")))
    preferred_video_ids = {os.path.basename(p)[: -len(preferred_suffix)] for p in preferred_paths}
    fallback_paths = sorted(glob.glob(os.path.join(args.sav_annotations_root, f"*{fallback_suffix}")))
    fallback_only_paths = [
        p for p in fallback_paths
        if os.path.basename(p)[: -len(fallback_suffix)] not in preferred_video_ids
    ]
    all_paths = [(p, args.masklet_type) for p in preferred_paths] + [
        (p, "auto" if args.masklet_type == "manual" else "manual") for p in fallback_only_paths
    ]

    if not all_paths:
        raise FileNotFoundError(
            f"No SA-V annotation files found under {args.sav_annotations_root} matching "
            f"*{preferred_suffix} or *{fallback_suffix}"
        )

    print(f"Found {len(all_paths)} video(s) ({len(preferred_paths)} {args.masklet_type}, "
          f"{len(fallback_only_paths)} {('auto' if args.masklet_type == 'manual' else 'manual')}-only fallback)\n")

    # Per-environment accumulators.
    per_env = {
        "Indoor": {"videos": 0, "buckets": [], "size_rel": [], "vis_changes": [], "objects_per_video": []},
        "Outdoor": {"videos": 0, "buckets": [], "size_rel": [], "vis_changes": [], "objects_per_video": []},
        "Other/Unlabeled": {"videos": 0, "buckets": [], "size_rel": [], "vis_changes": [], "objects_per_video": []},
    }
    env_type_counts = Counter()  # (environment, masklet_type_used) -> count

    for path, type_used in all_paths:
        with open(path) as f:
            data = json.load(f)

        environments = data.get("video_environment", [])
        if "Indoor" in environments and "Outdoor" not in environments:
            env_key = "Indoor"
        elif "Outdoor" in environments and "Indoor" not in environments:
            env_key = "Outdoor"
        elif not environments:
            env_key = "Other/Unlabeled"
        else:
            # Both tags present, or an unrecognized value -- keep separate
            # from a clean single-environment video rather than guessing.
            env_key = "Other/Unlabeled"

        env_type_counts[(env_key, type_used)] += 1

        bucket = per_env[env_key]
        bucket["videos"] += 1
        bucket["buckets"].extend(data.get("masklet_size_bucket", []))
        bucket["size_rel"].extend(data.get("masklet_size_rel", []))
        bucket["vis_changes"].extend(data.get("masklet_visibility_changes", []))
        bucket["objects_per_video"].append(data.get("masklet_num", 0))

    print("=== 1. Indoor / Outdoor / Other split ===")
    total_videos = sum(b["videos"] for b in per_env.values())
    for env_key, bucket in per_env.items():
        pct = 100 * bucket["videos"] / total_videos if total_videos else 0.0
        print(f"  {env_key:16s}: {bucket['videos']:5d} video(s)  ({pct:5.1f}%)")

    print("\n=== 2. manual vs. auto annotation source, by environment ===")
    for (env_key, type_used), count in sorted(env_type_counts.items()):
        print(f"  {env_key:16s} / {type_used:6s}: {count}")

    for env_key in ("Indoor", "Outdoor"):
        bucket = per_env[env_key]
        if bucket["videos"] == 0:
            print(f"\n=== {env_key}: no videos found, skipping detailed stats ===")
            continue

        print(f"\n=== 3. {env_key}: mask size_bucket distribution ===")
        pcts = _bucket_stats(bucket["buckets"])
        for b in ("small", "medium", "large"):
            print(f"  {b:8s}: {pcts[b]:5.1f}%")

        size_rel_stats = _percentiles(bucket["size_rel"])
        if size_rel_stats:
            print(f"\n=== 4. {env_key}: masklet_size_rel (area / resolution) ===")
            print(f"  min={size_rel_stats['min']:.5f}  p25={size_rel_stats['p25']:.5f}  "
                  f"median={size_rel_stats['median']:.5f}  p75={size_rel_stats['p75']:.5f}  "
                  f"max={size_rel_stats['max']:.5f}")

        if bucket["vis_changes"]:
            avg_vis = sum(bucket["vis_changes"]) / len(bucket["vis_changes"])
            frac_with_changes = sum(1 for v in bucket["vis_changes"] if v > 0) / len(bucket["vis_changes"])
            print(f"\n=== 5. {env_key}: masklet_visibility_changes (occlusion/reappearance) ===")
            print(f"  mean changes per object: {avg_vis:.2f}")
            print(f"  fraction of objects with >=1 visibility change: {frac_with_changes:.1%}")

        objects_per_video_stats = _percentiles([float(x) for x in bucket["objects_per_video"]])
        if objects_per_video_stats:
            print(f"\n=== 6. {env_key}: objects (masklets) per video ===")
            print(f"  min={objects_per_video_stats['min']:.0f}  p25={objects_per_video_stats['p25']:.0f}  "
                  f"median={objects_per_video_stats['median']:.0f}  p75={objects_per_video_stats['p75']:.0f}  "
                  f"max={objects_per_video_stats['max']:.0f}")

    print(
        "\n\n=== How to read this for the Nymeria-pretraining decision ===\n"
        "- If Indoor videos are a small fraction of this sample, scale your download estimate: "
        "e.g. if 1000 videos yielded only ~150 indoor, expect to need ~7x more raw downloads to "
        "reach a given indoor-only training-set size.\n"
        "- If Indoor's size_bucket/size_rel distribution looks similar to the FULL dataset's "
        "(62.5% large, median size_rel ~0.012 -- see prior sav_size_stats.py run), object size "
        "isn't a meaningful indoor/outdoor differentiator, so restricting to indoor wouldn't be "
        "expected to change the size-related half of the earlier mask-quality investigation.\n"
        "- If Indoor's visibility-change rate is LOWER than Outdoor's, that's real evidence indoor "
        "scenes are easier for tracking specifically (less occlusion churn), supporting the "
        "domain-mismatch hypothesis for why the full-SA-V run plateaued. If they're similar, "
        "occlusion difficulty isn't an indoor/outdoor story either, and the diffuse/textured mask "
        "pattern seen in dump_raw_masks.py is more likely just SA-V's general visual style/"
        "clutter, independent of environment -- weakening the case that an indoor-only SA-V "
        "subset would train meaningfully better than the full set did."
    )


if __name__ == "__main__":
    main()

