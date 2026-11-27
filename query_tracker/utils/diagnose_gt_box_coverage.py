"""
Diagnostic: do the DERIVED GT boxes actually cover their source masks?

Motivation: overlay review showed predicted boxes covering only part of an
object (e.g. half a keyboard). Before treating that as a model failure, it
is worth checking whether the TRAINING TARGET has the same defect -- if GT
boxes are truncated, the model is faithfully learning truncated boxes and
no amount of extra data or training fixes it.

The suspect is ytvis_dataloader._mask_to_bbox, which does NOT take the
bounding box of the whole mask. It first calls _largest_component(mask,
min_area_ratio=0.05), which DISCARDS every 8-connected component smaller
than 5% of the largest component's area, and only then takes min/max over
the surviving pixels. That filter exists for a real reason (stray
mask-propagation noise far from the object would otherwise stretch the box
across the frame -- see _largest_component's docstring), but it is
indiscriminate: a genuinely fragmented object (occluded mid-way, split by a
dark gap or a reflection) loses its smaller real parts too.

This script quantifies the damage by comparing, per annotated frame:
  - box_filtered: the box actually used for training (post-filter)
  - box_full:     the box over ALL nonzero mask pixels (no filter)
and reporting how much area the filter removed.

A large gap means GT boxes are systematically truncated and the annotation
derivation -- not the model -- is the thing to fix first.

Usage:
    python -m query_tracker.utils.diagnose_gt_box_coverage \
        --annotations-path /path/to/annotations.json \
        [--num-videos 20] [--seed 0] [--min-area-ratio 0.05]
"""

import argparse
import json
import random

import numpy as np

from query_tracker.ytvis_dataloader import _decode_segmentation, _largest_component


def _bbox_of(mask_bool: np.ndarray) -> tuple[float, float, float, float] | None:
    if not mask_bool.any():
        return None
    ys, xs = np.nonzero(mask_bool)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1]) if b else 0.0


def _iou(a, b) -> float:
    if a is None or b is None:
        return float("nan")
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--annotations-path", required=True)
    p.add_argument("--num-videos", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--min-area-ratio", type=float, default=0.05,
                   help="Must match ytvis_dataloader._largest_component's default (0.05).")
    p.add_argument("--max-frames-per-video", type=int, default=40)
    args = p.parse_args()

    with open(args.annotations_path) as f:
        data = json.load(f)

    anns_by_video = {}
    for ann in data["annotations"]:
        anns_by_video.setdefault(ann["video_id"], []).append(ann)

    videos = [v for v in data["videos"] if anns_by_video.get(v["id"])]
    picked = random.Random(args.seed).sample(videos, k=min(args.num_videos, len(videos)))

    area_ratios = []        # filtered_area / full_area  (1.0 = no damage)
    ious = []               # IoU(filtered, full)
    n_frames = n_multi = n_damaged = n_badly_damaged = 0
    component_counts = []
    worst = []

    for v in picked:
        h, w = v["height"], v["width"]
        for ann in anns_by_video[v["id"]]:
            segs = ann["segmentations"]
            idxs = list(range(len(segs)))
            if len(idxs) > args.max_frames_per_video:
                step = len(idxs) / args.max_frames_per_video
                idxs = [int(i * step) for i in range(args.max_frames_per_video)]
            for fi in idxs:
                mask = _decode_segmentation(segs[fi], h, w)
                if not mask.any():
                    continue
                n_frames += 1

                full_b = _bbox_of(mask.astype(bool))
                filt_b = _bbox_of(_largest_component(mask, args.min_area_ratio))
                if full_b is None or filt_b is None:
                    continue

                import cv2
                n_comp = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] - 1
                component_counts.append(n_comp)
                if n_comp > 1:
                    n_multi += 1

                ratio = _area(filt_b) / _area(full_b) if _area(full_b) > 0 else float("nan")
                area_ratios.append(ratio)
                ious.append(_iou(filt_b, full_b))
                if ratio < 0.99:
                    n_damaged += 1
                if ratio < 0.75:
                    n_badly_damaged += 1
                    worst.append((ratio, v["id"], ann.get("id"), fi, n_comp))

    if n_frames == 0:
        print("No annotated frames found.")
        return

    ar = np.array([r for r in area_ratios if not np.isnan(r)])
    iu = np.array([r for r in ious if not np.isnan(r)])
    cc = np.array(component_counts)

    print(f"=== {args.annotations_path} ===")
    print(f"videos sampled: {len(picked)}   annotated frames examined: {n_frames}")
    print()
    print(f"frames whose mask has >1 connected component: {n_multi} ({n_multi/n_frames:.1%})")
    print(f"  components per frame: mean={cc.mean():.2f}  median={np.median(cc):.0f}  max={cc.max()}")
    print()
    print("FILTERED box (what training uses) vs FULL-MASK box:")
    print(f"  area ratio (filtered/full): mean={ar.mean():.4f}  median={np.median(ar):.4f}  "
          f"p10={np.percentile(ar,10):.4f}  min={ar.min():.4f}")
    print(f"  IoU(filtered, full):        mean={iu.mean():.4f}  median={np.median(iu):.4f}  "
          f"p10={np.percentile(iu,10):.4f}  min={iu.min():.4f}")
    print()
    print(f"  frames where the filter SHRANK the box at all (<99% area): {n_damaged} ({n_damaged/n_frames:.1%})")
    print(f"  frames where it shrank it BADLY (<75% area):               {n_badly_damaged} ({n_badly_damaged/n_frames:.1%})")

    if worst:
        print("\n  worst cases (area_ratio, video_id, ann_id, frame, n_components):")
        for row in sorted(worst)[:12]:
            print(f"    {row[0]:.3f}  video={row[1]}  ann={row[2]}  frame={row[3]}  components={row[4]}")

    print()
    if n_badly_damaged / n_frames > 0.05:
        print("  => VERDICT: _largest_component is materially truncating GT boxes.")
        print("     The model is being TRAINED on truncated targets, so predicted boxes")
        print("     covering only part of an object is expected behavior, not a model")
        print("     failure. Fix the annotation derivation before adding data or training.")
    elif n_damaged / n_frames > 0.20:
        print("  => VERDICT: the filter shrinks many boxes slightly but rarely badly.")
        print("     Probably not the main cause of half-covered boxes; look at the model.")
    else:
        print("  => VERDICT: GT boxes track their masks closely. Truncation seen in")
        print("     overlays is a MODEL prediction problem, not an annotation defect.")


if __name__ == "__main__":
    main()

