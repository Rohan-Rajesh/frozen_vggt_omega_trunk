"""
Standalone diagnostic: scans a YTVIS-style annotations.json for frame-
instances whose decoded mask has more than one significant connected
component (see ytvis_dataloader._largest_component's docstring -- the
exact issue found and partially fixed via video 54/frame 92 during this
project's mask-to-box conversion: id=83's mask there had a tiny stray blob
near an unrelated person, and id=81's mask genuinely spanned two separate
trays), and writes an annotation overlay PNG for every OFFENDING frame
only -- not a full annotation-check pass over the whole dataset.

This is intentionally NOT a two-step "run this, then separately run
check_annotations.py on what it finds" workflow -- offending frames are
rendered directly by this script (reusing check_annotations.py's own
_overlay_gt_tracks), so a single run produces both the numeric summary and
the specific images to look at.

"Offending" means: the mask's connected components include at least one
that survives ytvis_dataloader._largest_component's default 5% area-ratio
filter alongside another (i.e. genuinely ambiguous -- either a real
multi-region object like the two-tray case, or a stray blob large enough
to not obviously be noise) -- see --min-area-ratio. A tiny (<5% of the
largest) stray component is EXPECTED to already be handled correctly by
training (silently filtered out), so by default this script does NOT flag
those as offenders (a frame flagged here has 2+ post-filter components,
meaning training's box will span more than one region) -- pass
--include-filtered-stray to also flag frames where a stray blob exists but
falls below the filter threshold, for a fuller picture of mask noise even
where training already handles it correctly.

SPLIT PREVIEW (--preview-split, the main mode now)
-----------------------------------------------------------------------
Manual review of offending frames (via an earlier version of this script)
found that in most cases the disconnected regions are cleanly separated,
genuinely distinct objects mistakenly sharing one annotation id (e.g. two
physically separate trays, not one tray with a stray-pixel artifact) --
this mode computes what SPLITTING that annotation into separate per-
component tracks would look like, and renders each proposed new sub-
object in its own distinct color, WITHOUT modifying/writing a new
annotations.json (that's a deliberate follow-up step once the split logic
itself is visually validated against real offending frames -- see
split_offending_annotation's docstring for the cross-frame identity-
tracking algorithm).

COUNT-ONLY MODE (--count-only)
-----------------------------------------------------------------------
Pure counting pass, streamed video by video (scan_videos_streaming) rather
than batch-scanned like the default mode: walks data["videos"] IN ORDER,
stopping at each video's FIRST offending frame (no need to check the rest
of that video's annotations once one offender is found), and prints a
LIVE, single updating line as it goes -- "offenders: N/M videos checked" --
so progress is visible in real time on a large dataset instead of only a
final summary after the whole scan completes. Reports how many DISTINCT
VIDEOS have at least one offending frame (a video with 5 offending frames
still counts once). No --frames-root needed (no images are ever read), no
--output-dir written. Mutually exclusive with --preview-split.

Usage:
    python -m query_tracker.utils.diagnose_multi_component_masks \
        --annotations-path /path/to/train_root/annotations.json \
        --frames-root /path/to/train_root/frames \
        --output-dir ./diag_out/multi_component \
        [--min-area-ratio 0.05] [--max-offenders 200] \
        [--include-filtered-stray] [--preview-split] \
        [--max-centroid-distance-fraction 0.3] [--video-id 54]

    # Or, for a quick dataset-wide count with no images/output:
    python -m query_tracker.utils.diagnose_multi_component_masks \
        --annotations-path /path/to/train_root/annotations.json \
        --count-only

    # Or, to re-check/re-render just one already-known video (any mode):
    python -m query_tracker.utils.diagnose_multi_component_masks \
        --annotations-path /path/to/train_root/annotations.json \
        --frames-root /path/to/train_root/frames \
        --output-dir ./diag_out/multi_component \
        --preview-split --video-id 54
"""

import argparse
import json
import os

import cv2
import numpy as np

from query_tracker.utils.check_annotations import _overlay_gt_tracks
from query_tracker.ytvis_dataloader import _decode_segmentation


def _merged_components(mask: np.ndarray, merge_gap_pixels: int) -> list[np.ndarray]:
    """mask: (H, W) uint8/bool. Returns a list of (H, W) bool component
    masks -- the mask's 8-connected components, but with any components
    that are within `merge_gap_pixels` of each other unioned back into one
    (e.g. a chair's seat-cushion region and its frame/legs region,
    separated only by a thin sliver of background pixels -- one real
    object that happens to be pixel-disconnected, not two objects).

    Implementation: dilate a COPY of the mask by merge_gap_pixels (bridging
    small gaps), run connected-components on the DILATED mask to decide
    which of the ORIGINAL (undilated) components fall under the same
    dilated blob, then union those original components' pixels together --
    the dilation is used only to decide GROUPING, never to grow/distort the
    actual mask pixels that get returned. merge_gap_pixels=0 is a no-op
    (plain 8-connected components, unmerged).
    """
    num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8,
    )
    if num_labels <= 1:
        return []
    original_components = [labels == label for label in range(1, num_labels)]
    if merge_gap_pixels <= 0 or len(original_components) <= 1:
        return original_components

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * merge_gap_pixels + 1, 2 * merge_gap_pixels + 1))
    dilated = cv2.dilate(mask.astype(np.uint8), kernel)
    dilated_num_labels, dilated_labels, _s, _c = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    # Which dilated-blob label does each ORIGINAL component fall under?
    # (An original component's own pixels are a subset of the dilated
    # mask's foreground, so this lookup is always well-defined.)
    groups: dict[int, list[np.ndarray]] = {}
    for component in original_components:
        ys, xs = np.nonzero(component)
        dilated_label = int(dilated_labels[ys[0], xs[0]])
        groups.setdefault(dilated_label, []).append(component)

    merged = []
    for group in groups.values():
        if len(group) == 1:
            merged.append(group[0])
        else:
            union = group[0].copy()
            for component in group[1:]:
                union |= component
            merged.append(union)
    return merged


def _component_areas(mask: np.ndarray, merge_gap_pixels: int = 0) -> np.ndarray:
    """mask: (H, W) uint8/bool. Returns a sorted-descending array of each
    (post-merge, see _merged_components) component's pixel area (empty
    array if mask is all zero)."""
    components = _merged_components(mask, merge_gap_pixels)
    if not components:
        return np.array([], dtype=np.int64)
    areas = np.array([int(c.sum()) for c in components], dtype=np.int64)
    return np.sort(areas)[::-1]


def _significant_components(
    mask: np.ndarray, min_area_ratio: float, merge_gap_pixels: int = 0,
) -> list[tuple[np.ndarray, tuple[float, float]]]:
    """mask: (H, W) uint8/bool. Returns [(component_mask, centroid), ...]
    for every post-merge (see _merged_components) component whose area is
    at least `min_area_ratio` of the largest component's area (same filter
    ytvis_dataloader._largest_component applies at training time) --
    sub-threshold stray blobs are excluded entirely, since they're not
    candidates for a real split, only noise the existing training-time
    filter already drops. Empty list if the mask has no foreground
    pixels."""
    components = _merged_components(mask, merge_gap_pixels)
    if not components:
        return []
    areas = [int(c.sum()) for c in components]
    largest = max(areas)
    result = []
    for component_mask, area in zip(components, areas):
        if area >= min_area_ratio * largest:
            ys, xs = np.nonzero(component_mask)
            centroid = (float(xs.mean()), float(ys.mean()))
            result.append((component_mask, centroid))
    return result


def split_offending_annotation(
    ann: dict, height: int, width: int, min_area_ratio: float, max_centroid_distance: float,
    merge_gap_pixels: int = 0,
) -> list[list[np.ndarray | None]] | None:
    """ann: one annotation dict (a single original track id). Attempts to
    split it into multiple temporally-consistent sub-object tracks by
    following each frame's significant connected components (see
    _significant_components) across the video. merge_gap_pixels: see
    _merged_components -- components within this many pixels of each other
    are treated as one (e.g. a chair's seat cushion and frame/legs,
    separated only by a thin background gap) before the split logic ever
    sees them, so a genuinely-one-object mask with a small internal gap
    isn't mistaken for two objects.

    Algorithm, frame by frame in order:
      - Decode the frame's mask, find its significant components.
      - If this is the first frame with any components, one sub-object per
        component (seeds the sub-object list).
      - Otherwise, greedily match this frame's components to EXISTING sub-
        objects by nearest centroid (each existing sub-object's "current
        position" is its most recently assigned frame's centroid, so a
        multi-frame gap doesn't prevent re-matching later): the closest
        (component, sub-object) pair under max_centroid_distance is
        assigned first, then the next-closest among what's left, and so on.
        A component with no sub-object within max_centroid_distance starts
        a NEW sub-object (e.g. a second tray entering the frame for the
        first time). A sub-object with no assigned component this frame is
        marked absent for this frame.
      - A frame with exactly one component is matched the same way (nearest
        existing sub-object) -- this is what "assign to nearest sub-object
        by centroid distance" for single-component (merged/occluded) frames
        means in practice, since it's just the N=1 case of the same
        nearest-centroid assignment, not a separate code path.

    Returns None if the annotation never has more than one simultaneous
    sub-object in any frame (i.e. nothing to split -- either a clean single
    track, or only ever a filtered-out stray blob). Otherwise returns a
    list of sub-object segmentation lists, each the same length as
    ann["segmentations"], with a (H, W) bool array where that sub-object is
    present and None where it's absent -- NOT re-encoded to RLE/polygon
    (this is a preview/visualization structure, not a file-writing one).
    """
    num_frames = len(ann["segmentations"])
    # Each sub-object: {"last_centroid": (x, y), "masks": [None] * num_frames}
    sub_objects: list[dict] = []
    max_simultaneous = 0

    for frame_idx, seg in enumerate(ann["segmentations"]):
        if seg is None or seg == []:
            continue
        mask = _decode_segmentation(seg, height, width)
        components = _significant_components(mask, min_area_ratio, merge_gap_pixels)
        if not components:
            continue
        max_simultaneous = max(max_simultaneous, len(components))

        if not sub_objects:
            for component_mask, centroid in components:
                sub_objects.append({"last_centroid": centroid, "masks": [None] * num_frames})
                sub_objects[-1]["masks"][frame_idx] = component_mask
            continue

        # Greedy nearest-centroid assignment: build a full pairwise distance
        # matrix (components x existing sub-objects), then repeatedly take
        # the globally-closest remaining pair -- avoids a component "losing"
        # its rightful sub-object to a worse-but-earlier-processed component
        # the way a naive per-component greedy loop could.
        pending_components = list(range(len(components)))
        pending_subs = list(range(len(sub_objects)))
        pairs = []
        for ci in pending_components:
            for si in pending_subs:
                cx, cy = components[ci][1]
                sx, sy = sub_objects[si]["last_centroid"]
                dist = ((cx - sx) ** 2 + (cy - sy) ** 2) ** 0.5
                pairs.append((dist, ci, si))
        pairs.sort(key=lambda p: p[0])

        assigned_components = set()
        assigned_subs = set()
        for dist, ci, si in pairs:
            if ci in assigned_components or si in assigned_subs:
                continue
            if dist > max_centroid_distance:
                continue
            component_mask, centroid = components[ci]
            sub_objects[si]["masks"][frame_idx] = component_mask
            sub_objects[si]["last_centroid"] = centroid
            assigned_components.add(ci)
            assigned_subs.add(si)

        # Unassigned components (too far from every existing sub-object) start new sub-objects.
        for ci in pending_components:
            if ci in assigned_components:
                continue
            component_mask, centroid = components[ci]
            sub_objects.append({"last_centroid": centroid, "masks": [None] * num_frames})
            sub_objects[-1]["masks"][frame_idx] = component_mask

    if max_simultaneous <= 1 or len(sub_objects) <= 1:
        return None
    return [sub_object["masks"] for sub_object in sub_objects]


def _frame_offender_record(
    seg, height: int, width: int, min_area_ratio: float, include_filtered_stray: bool,
    merge_gap_pixels: int = 0,
) -> dict | None:
    """seg: one frame's raw segmentation entry (RLE dict, polygon list, or
    None/[]). Returns an offender record ({areas, num_components,
    num_components_above_threshold}) if this frame offends (per
    --min-area-ratio/--include-filtered-stray, see module docstring), else
    None. merge_gap_pixels: see _merged_components -- applied BEFORE the
    offender check, so a mask that's only disconnected by a small gap (not
    a real multi-object case) never counts as offending in the first
    place. Shared by both scan_annotations (batch mode) and
    scan_videos_streaming (count-only mode) so the offender definition
    itself lives in exactly one place."""
    if seg is None or seg == []:
        return None
    mask = _decode_segmentation(seg, height, width)
    areas = _component_areas(mask, merge_gap_pixels)
    if areas.size <= 1:
        return None  # single (or zero) component -- nothing ambiguous here

    largest = areas[0]
    num_above_threshold = int((areas >= min_area_ratio * largest).sum())

    is_offender = num_above_threshold > 1
    is_filtered_stray = not is_offender and areas.size > 1  # has stray blob(s), but filter already handles it
    if not (is_offender or (include_filtered_stray and is_filtered_stray)):
        return None
    return {
        "areas": areas.tolist(),
        "num_components": int(areas.size),
        "num_components_above_threshold": num_above_threshold,
    }


def scan_annotations(
    data: dict, min_area_ratio: float, include_filtered_stray: bool, merge_gap_pixels: int = 0,
) -> list[dict]:
    """Returns a list of offender records, each:
    {video_id, ann_id, frame_idx, areas (sorted desc), num_components,
     num_components_above_threshold}, one per offending frame-instance,
    in the order found (videos/annotations/frames, all in file order)."""
    videos_by_id = {v["id"]: v for v in data["videos"]}
    offenders = []

    for ann in data["annotations"]:
        video = videos_by_id.get(ann.get("video_id"))
        if video is None:
            continue  # orphaned annotation -- see validate_ytvis.py, not this script's concern
        height, width = video["height"], video["width"]

        for frame_idx, seg in enumerate(ann.get("segmentations", [])):
            record = _frame_offender_record(
                seg, height, width, min_area_ratio, include_filtered_stray, merge_gap_pixels,
            )
            if record is not None:
                offenders.append({"video_id": ann["video_id"], "ann_id": ann["id"], "frame_idx": frame_idx, **record})

    return offenders


def scan_videos_streaming(
    data: dict, min_area_ratio: float, include_filtered_stray: bool, merge_gap_pixels: int = 0,
):
    """Generator, walking `data["videos"]` IN ORDER (unlike scan_annotations,
    which is annotation-ordered) -- yields (video_index, video_id,
    is_offending) once per video, stopping at that video's FIRST offending
    frame (across any of its annotations) rather than checking every
    remaining annotation/frame once one is already found, since --count-
    only only needs a yes/no per video. Powers the live running count in
    --count-only mode (see main()) -- a generator rather than returning a
    finished list so main() can print progress as each video is checked,
    not only after the full dataset has been scanned."""
    anns_by_video_id: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

    for video_index, video in enumerate(data["videos"]):
        video_id = video["id"]
        height, width = video["height"], video["width"]
        is_offending = False
        for ann in anns_by_video_id.get(video_id, []):
            for seg in ann.get("segmentations", []):
                record = _frame_offender_record(
                    seg, height, width, min_area_ratio, include_filtered_stray, merge_gap_pixels,
                )
                if record is not None:
                    is_offending = True
                    break
            if is_offending:
                break
        yield video_index, video_id, is_offending


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style annotations.json.")
    parser.add_argument(
        "--frames-root", default=None,
        help="Directory that video[\"file_names\"] entries are relative to. Required unless "
             "--count-only (count-only never reads frame images, only annotations.json).",
    )
    parser.add_argument(
        "--video-id", type=int, default=None,
        help="Only scan/render this single video id, instead of the whole dataset -- applies "
             "uniformly to --count-only, the default scan, and --preview-split (filters "
             "data[\"videos\"]/data[\"annotations\"] down to just this video before any scan "
             "runs). Useful for quickly re-checking one video after a fix, or investigating a "
             "specific video already known to be an offender, without re-scanning everything.",
    )
    parser.add_argument("--output-dir", default="./diag_out/multi_component")
    parser.add_argument(
        "--count-only", action="store_true",
        help="Pure counting mode: scan every annotation/frame and report how many DISTINCT "
             "VIDEOS contain at least one offending frame (a video counts once no matter how many "
             "of its frames/annotations offend) -- no images read, no output-dir written, no "
             "--frames-root needed. Mutually exclusive with --preview-split. Much faster than the "
             "default mode for getting a first read on how widespread the problem is across a "
             "large dataset before spending time on the per-frame overlay rendering.",
    )
    parser.add_argument(
        "--min-area-ratio", type=float, default=0.05,
        help="Same threshold as ytvis_dataloader._largest_component's default (0.05) -- a "
             "component below this fraction of the largest component's area is what training "
             "already silently filters out. Frames with MORE THAN ONE component surviving this "
             "threshold are flagged as offenders by default.",
    )
    parser.add_argument(
        "--include-filtered-stray", action="store_true",
        help="Also flag (and render) frames with exactly one component above --min-area-ratio "
             "plus one or more smaller stray components that training's filter already correctly "
             "drops -- off by default, since those frames don't actually produce a bad box under "
             "the current code. Useful for a fuller picture of raw annotation noise.",
    )
    parser.add_argument(
        "--max-offenders", type=int, default=200,
        help="Cap on how many offending frames to render as PNGs (200 default) -- the numeric "
             "summary always covers every offender found, but rendering every single one on a "
             "large dataset could produce an unmanageable number of files.",
    )
    parser.add_argument(
        "--preview-split", action="store_true",
        help="For every offending annotation (not just the flagged frame), compute a proposed "
             "split into separate temporally-tracked sub-objects (see split_offending_annotation's "
             "docstring) and render each sub-object in its own distinct color on every originally-"
             "offending frame -- a PREVIEW only, does not write a modified annotations.json.",
    )
    parser.add_argument(
        "--max-centroid-distance-fraction", type=float, default=0.3,
        help="Only used with --preview-split. Max distance (as a fraction of "
             "sqrt(height^2+width^2), the frame diagonal) between a component's centroid and an "
             "existing sub-object's last-known centroid for them to be matched as the same "
             "sub-object across frames -- beyond this, a component starts a new sub-object "
             "instead (0.3 default: roughly \"under a third of the frame's diagonal away\").",
    )
    parser.add_argument(
        "--merge-gap-pixels", type=int, default=0,
        help="Treat components within this many pixels of each other as ONE component (via "
             "morphological dilation, see _merged_components) BEFORE any offender/split decision "
             "is made -- for a genuinely single object that's pixel-disconnected only by a thin "
             "gap (e.g. a chair's seat cushion separated from its frame/legs by a sliver of "
             "background), rather than two truly separate objects. 0 (default) disables merging -- "
             "exact 8-connectivity only, matching training's own _largest_component behavior. Try "
             "a small value (e.g. 3-10, scaled to your image resolution) if --preview-split is "
             "splitting objects that are actually whole.",
    )
    args = parser.parse_args()
    if args.count_only and args.preview_split:
        parser.error("--count-only and --preview-split are mutually exclusive")
    if not args.count_only and args.frames_root is None:
        parser.error("--frames-root is required unless --count-only")

    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    if args.video_id is not None:
        matching_videos = [v for v in data["videos"] if v["id"] == args.video_id]
        if not matching_videos:
            parser.error(f"--video-id {args.video_id} not found in {args.annotations_path}")
        data = {
            "videos": matching_videos,
            "annotations": [ann for ann in data["annotations"] if ann.get("video_id") == args.video_id],
            "categories": data.get("categories", []),
        }
        print(f"--video-id {args.video_id}: restricting to {len(data['annotations'])} annotation(s) "
              f"on this video only.")

    if args.count_only:
        total_videos = len(data["videos"])
        print(f"Checking {total_videos} video(s) (min_area_ratio={args.min_area_ratio})...")
        offending_count = 0
        for video_index, video_id, is_offending in scan_videos_streaming(
            data, args.min_area_ratio, args.include_filtered_stray, args.merge_gap_pixels,
        ):
            if is_offending:
                offending_count += 1
            print(f"\roffenders: {offending_count}/{video_index + 1} videos checked", end="", flush=True)
        print()  # newline after the final in-place progress line
        print(f"\n{offending_count}/{total_videos} video(s) have at least one offending frame "
              f"({100 * offending_count / total_videos:.1f}%).")
        return

    print(
        f"Scanning {len(data['annotations'])} annotation(s) across {len(data['videos'])} "
        f"video(s) for multi-component masks (min_area_ratio={args.min_area_ratio})..."
    )
    offenders = scan_annotations(data, args.min_area_ratio, args.include_filtered_stray, args.merge_gap_pixels)

    if not offenders:
        print("\nNo offending frames found -- every decoded mask has at most one significant "
              "connected component.")
        return

    offenders.sort(key=lambda o: o["num_components_above_threshold"], reverse=True)

    print(f"\nFound {len(offenders)} offending frame-instance(s).")
    flagged_offenders = [o for o in offenders if o["num_components_above_threshold"] > 1]
    stray_only_offenders = [o for o in offenders if o["num_components_above_threshold"] <= 1]
    print(f"  {len(flagged_offenders)} with 2+ components surviving the area-ratio filter "
          f"(these WILL produce a box spanning multiple regions under current training code)")
    if args.include_filtered_stray:
        print(f"  {len(stray_only_offenders)} with only a filtered-out stray component "
              f"(training already handles these correctly)")

    videos_by_id = {v["id"]: v for v in data["videos"]}
    anns_by_id = {ann["id"]: ann for ann in data["annotations"]}

    to_render = offenders[: args.max_offenders]
    if len(offenders) > args.max_offenders:
        print(
            f"\nRendering the {args.max_offenders} worst offender(s) (by component count) -- "
            f"raise --max-offenders to render more."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nRendering {len(to_render)} offending frame(s) to {args.output_dir}...")

    split_cache: dict[int, list[list[np.ndarray | None]] | None] = {}  # ann_id -> split result (or None)
    num_split_annotations = 0

    for i, offender in enumerate(to_render):
        video = videos_by_id[offender["video_id"]]
        ann = anns_by_id[offender["ann_id"]]
        frame_idx = offender["frame_idx"]
        frame_path = os.path.join(args.frames_root, video["file_names"][frame_idx])
        if not os.path.isfile(frame_path):
            print(f"  WARNING: frame not found at {frame_path}, skipping offender {i}")
            continue

        raw_h, raw_w = video["height"], video["width"]

        if args.preview_split:
            if ann["id"] not in split_cache:
                max_centroid_distance = args.max_centroid_distance_fraction * (raw_h ** 2 + raw_w ** 2) ** 0.5
                split_cache[ann["id"]] = split_offending_annotation(
                    ann, raw_h, raw_w, args.min_area_ratio, max_centroid_distance, args.merge_gap_pixels,
                )
                if split_cache[ann["id"]] is not None:
                    num_split_annotations += 1
            split_result = split_cache[ann["id"]]

            if split_result is not None:
                sub_masks = [sub[frame_idx] for sub in split_result]
                track_ids = [f"{ann['id']}_{j}" for j in range(len(split_result))]
                overlay = _overlay_gt_tracks(frame_path, sub_masks, [None] * len(sub_masks), track_ids)
                out_name = (
                    f"video_{offender['video_id']}_ann_{offender['ann_id']}_frame_{frame_idx}_"
                    f"SPLIT_into_{len(split_result)}.png"
                )
                overlay.save(os.path.join(args.output_dir, out_name))
                continue
            # else: fall through and render the unsplit mask (split logic found nothing to split
            # here, e.g. this offender was only a filtered-stray case included via
            # --include-filtered-stray, not a genuine multi-component offender).

        mask = _decode_segmentation(ann["segmentations"][frame_idx], raw_h, raw_w).astype(bool)
        overlay = _overlay_gt_tracks(frame_path, [mask], [None], [ann["id"]])
        out_name = (
            f"video_{offender['video_id']}_ann_{offender['ann_id']}_frame_{frame_idx}_"
            f"components_{offender['num_components']}.png"
        )
        overlay.save(os.path.join(args.output_dir, out_name))

    print(f"\nDone. {min(len(to_render), args.max_offenders)} image(s) written to {args.output_dir}/")
    if args.preview_split:
        print(f"{num_split_annotations} annotation(s) had a proposed split (rendered with one "
              f"color per new sub-object).")
    print("\nWorst 10 offenders (by components surviving the area-ratio filter):")
    for offender in offenders[:10]:
        print(
            f"  video_id={offender['video_id']} ann_id={offender['ann_id']} "
            f"frame={offender['frame_idx']}: areas={offender['areas']} "
            f"({offender['num_components_above_threshold']} above threshold)"
        )


if __name__ == "__main__":
    main()

