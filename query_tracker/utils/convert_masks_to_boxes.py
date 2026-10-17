"""
Standalone inspection/archival script: converts a mask-based YTVIS-style
annotations.json (per-frame RLE/polygon "segmentations") into a box-native
annotations.json (per-frame [x, y, w, h] "bboxes", pixel coordinates at
each video's own native height/width) -- the same tight-bbox-from-mask
primitive ytvis_dataloader.py's _mask_to_bbox uses internally at training
time, materialized to disk instead of computed on the fly.

NOT required for training or eval: YTVISDataset (ytvis_dataloader.py)
already derives boxes from mask annotations at load time, and eval.py's
ground-truth loading (_sampled_ground_truth_annotation) does the same via
the dataloader -- neither ever reads a "bboxes" field from an input
annotations.json. This script exists purely so you can inspect the
converted boxes directly (e.g. open the JSON, or point check_annotations.py-
style tooling at it), diff box coverage against the source masks, or keep a
lighter-weight archival copy of a dataset with segmentations stripped out.

Frame count/order is preserved 1:1 from the source annotations -- boxes are
computed at each frame's native resolution (video["height"]/["width"]),
NOT resized/cropped the way ytvis_dataloader.py's training-time boxes are
(those are computed post-crop/resize to match a specific training
resolution; this script's boxes are resolution-independent [0,1] would
require a target size, but pixel coordinates need none, so native size is
used here, matching COCO/YTVIS's own [x, y, w, h] convention for
"bboxes" -- see ytvis_gt_dt.py's module docstring for why eval's in-memory
GT dicts use this same pixel-coordinate convention).

Usage:
    python -m query_tracker.utils.convert_masks_to_boxes \
        --annotations-path /path/to/train_root/annotations.json \
        --output-path /path/to/train_root/annotations_boxes.json
"""

import argparse
import json

import numpy as np

from query_tracker.ytvis_dataloader import _decode_segmentation, _largest_component


def _mask_to_pixel_bbox(mask) -> tuple[list[float] | None, int]:
    """mask: (H, W) uint8/bool. Returns (box, num_components_kept):
    box is [x, y, w, h] in pixel coordinates -- the tight bounding box of
    the LARGEST-AREA-RATIO-FILTERED connected components of the mask's
    nonzero pixels (see ytvis_dataloader._largest_component's docstring for
    why: these annotations occasionally have a small disconnected stray
    blob far from the real object, which would otherwise blow up the box to
    span both; conversely, some instances genuinely span multiple
    substantial regions in one frame, e.g. two physically separate trays
    sharing one track id, which _largest_component's area-ratio threshold
    correctly keeps) -- or None if the mask is entirely zero (this script's
    absent-frame convention, matching ytvis_gt_dt.py's/eval.py's "bboxes"
    field: None per frame where the instance isn't present, not
    ytvis_dataloader.py's ABSENT_BOX_SENTINEL, which is specific to
    training's [0,1]-normalized (cx,cy,w,h) tensors). num_components_kept
    is surfaced back to the caller purely for --verbose logging, to flag
    frames whose converted box spans more than one disconnected mask
    region (worth a human glance -- either a real multi-region object, like
    the two-tray case this script's logging caught during development, or
    still-unnoticed annotation noise)."""
    if not mask.any():
        return None, 0
    filtered = _largest_component(mask)
    ys, xs = np.nonzero(filtered)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    import cv2

    num_components_kept = cv2.connectedComponents(filtered.astype(np.uint8), connectivity=8)[0] - 1
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)], num_components_kept


def convert_annotations(data: dict, verbose: bool = False) -> dict:
    """data: a loaded YTVIS-style annotations.json dict (see
    ytvis_dataloader.py's module docstring for the expected mask-based
    schema). Returns a new dict with every annotation's "segmentations"
    replaced by "bboxes" (same length, per-frame [x,y,w,h] or None) --
    "videos"/"categories" are carried over unchanged. If `verbose`, logs
    per-video progress and flags any frame whose converted box was kept
    from more than one disconnected mask region (see
    _mask_to_pixel_bbox's docstring)."""
    videos_by_id = {v["id"]: v for v in data["videos"]}
    anns_by_video_id: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

    converted_annotations = []
    for video_idx, video in enumerate(data["videos"]):
        video_id = video["id"]
        height, width = video["height"], video["width"]
        video_anns = anns_by_video_id.get(video_id, [])
        if verbose:
            print(
                f"[{video_idx + 1}/{len(data['videos'])}] video_id={video_id}: "
                f"converting {len(video_anns)} annotation(s)..."
            )

        for ann in video_anns:
            bboxes = []
            multi_component_frames = []
            for frame_idx, segm in enumerate(ann["segmentations"]):
                mask = _decode_segmentation(segm, height, width)
                box, num_components_kept = _mask_to_pixel_bbox(mask)
                bboxes.append(box)
                if num_components_kept > 1:
                    multi_component_frames.append(frame_idx)

            if verbose and multi_component_frames:
                print(
                    f"    ann_id={ann['id']}: box spans multiple disconnected mask regions on "
                    f"{len(multi_component_frames)} frame(s) (e.g. frame {multi_component_frames[0]}) "
                    f"-- worth a visual spot check via check_annotations.py"
                )

            new_ann = dict(ann)
            del new_ann["segmentations"]
            new_ann["bboxes"] = bboxes
            converted_annotations.append(new_ann)

    return {
        "videos": data["videos"],
        "annotations": converted_annotations,
        "categories": data.get("categories", []),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a mask-based YTVIS-style annotations.json.")
    parser.add_argument("--output-path", required=True, help="Path to write the box-native annotations.json to.")
    parser.add_argument(
        "--verbose", action="store_true",
        help="Log per-video conversion progress and flag any annotation/frame whose converted box "
             "was kept from more than one disconnected mask region (see _mask_to_pixel_bbox's "
             "docstring) -- useful for spotting real multi-region objects vs. lingering annotation "
             "noise without inspecting every frame by hand.",
    )
    args = parser.parse_args()

    print(f"Reading {args.annotations_path}...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    print(f"Converting {len(data['annotations'])} annotation(s) across {len(data['videos'])} video(s)...")
    converted = convert_annotations(data, verbose=args.verbose)

    num_present = sum(1 for ann in converted["annotations"] for box in ann["bboxes"] if box is not None)
    num_total = sum(len(ann["bboxes"]) for ann in converted["annotations"])
    print(f"  {num_present}/{num_total} frame-instance entries have a real box (rest are absent/empty masks)")

    print(f"Writing {args.output_path}...")
    with open(args.output_path, "w") as f:
        json.dump(converted, f)
    print(f"Wrote {args.output_path}")


if __name__ == "__main__":
    main()

