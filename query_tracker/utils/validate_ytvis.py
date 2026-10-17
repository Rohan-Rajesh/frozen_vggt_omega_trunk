"""
Standalone validator: checks whether a YTVIS-style annotations JSON + frames
directory actually matches what query_tracker/ytvis_dataloader.py's
YTVISDataset expects, BEFORE kicking off a real (possibly long) training
run against it.

Checks, in order (stops at the first category of failure so error messages
stay focused, but reports ALL problems found within a category rather than
just the first):
  1. JSON top-level structure: "videos"/"annotations" keys present, each
     entry has the required fields ytvis_dataloader.py reads.
  2. Frame files actually exist on disk for EVERY frame of every sampled
     video (not just file_names[0] -- catches a video whose first frame
     happens to exist but is missing frames partway through, e.g. a failed/
     partial upload or transfer).
  3. Segmentation format: every non-null segmentation entry decodes cleanly
     via pycocotools (RLE dict or polygon list, matching
     ytvis_dataloader._decode_segmentation's two supported formats).
  4. Basic dataset stats: video count, annotation count, distinct
     category_id values present (informational only -- this repo forces
     every label to 1 regardless, see ytvis_dataloader.py, so real
     category diversity doesn't need to match anything, just confirms the
     file isn't empty/degenerate).
  5. Annotation<->video cross-reference: annotations whose video_id has no
     matching entry in "videos" (dropped silently by YTVISDataset today,
     since it only ever looks up annos FROM a video, never the reverse --
     see ytvis_dataloader.py's __init__ -- so an orphaned annotation is not
     a crash, just silently-lost training signal) and videos with zero
     annotations (informational -- may be legitimate, e.g. a video
     genuinely has no reconstructable objects, or may indicate a labeling
     gap worth investigating).
  6. Orphaned frame files (--check-orphaned-frames, off by default --
     requires walking frames_root's full directory tree, can be slow on a
     large dataset): image files physically present under --frames-root
     that no video's file_names references at all -- doesn't break
     training (YTVISDataset only ever reads files IT knows about), but is
     useful for spotting a frames directory that's drifted out of sync with
     its annotations.json (e.g. frames re-extracted/renamed after
     annotation, or annotations regenerated against a different frame
     sample than what's on disk).

Usage:
    python -m query_tracker.utils.validate_ytvis \
        --annotations-path /path/to/train_gt.json \
        --frames-root /path/to/train/JPEGImages \
        [--max-videos-to-check 50] [--check-orphaned-frames]
"""

import argparse
import json
import os
import random

from pycocotools import mask as mask_util


def _check_top_level_structure(data: dict) -> list[str]:
    errors = []
    for key in ("videos", "annotations"):
        if key not in data:
            errors.append(f"Missing top-level key: {key!r}")
    if errors:
        return errors

    for i, video in enumerate(data["videos"]):
        for field in ("id", "file_names", "height", "width", "length"):
            if field not in video:
                errors.append(f'videos[{i}] missing field "{field}" (video id={video.get("id", "?")})')
    for i, ann in enumerate(data["annotations"]):
        for field in ("id", "video_id", "category_id", "segmentations"):
            if field not in ann:
                errors.append(f'annotations[{i}] missing field "{field}" (annotation id={ann.get("id", "?")})')
    return errors


def _check_frames_exist(data: dict, frames_root: str, max_videos_to_check: int) -> list[str]:
    errors = []
    videos = data["videos"]
    sample = videos if len(videos) <= max_videos_to_check else random.sample(videos, max_videos_to_check)

    for video in sample:
        video_id = video.get("id", "?")
        file_names = video.get("file_names", [])
        if not file_names:
            errors.append(f"video id={video_id} has an empty file_names list")
            continue
        first_path = os.path.join(frames_root, file_names[0])
        if not os.path.isfile(first_path):
            errors.append(
                f"video id={video_id}: frame file not found at {first_path} "
                f"(from file_names[0]={file_names[0]!r}) -- check --frames-root points at the "
                f"right directory (e.g. YTVIS-2022 uses <split>/JPEGImages/<video_id>/..., not "
                f"a \"frames/\" subdirectory)"
            )
            continue  # frames-root is likely just wrong for this video -- skip the per-frame scan below
        missing = [
            name for name in file_names
            if not os.path.isfile(os.path.join(frames_root, name))
        ]
        if missing:
            errors.append(
                f"video id={video_id}: {len(missing)}/{len(file_names)} frame file(s) missing "
                f"(first frame exists, so --frames-root is right -- this video is likely "
                f"partially transferred/uploaded), e.g. {missing[0]!r}"
            )
    return errors


def _check_annotation_video_cross_reference(data: dict) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). errors: annotations referencing a
    video_id absent from "videos" -- YTVISDataset never crashes on this
    (it only ever looks up annotations FROM a video via anns_by_vid, never
    validates the reverse), so an orphaned annotation is silently-dropped
    training signal, not a crash, and would otherwise go unnoticed.
    warnings: videos with zero annotations -- not necessarily a problem
    (see this function's caller), reported separately from real errors."""
    video_ids = {v["id"] for v in data["videos"]}
    errors = []
    orphaned_count = 0
    for ann in data["annotations"]:
        if ann.get("video_id") not in video_ids:
            orphaned_count += 1
            if orphaned_count <= 20:
                errors.append(
                    f'annotation id={ann.get("id", "?")} references video_id='
                    f'{ann.get("video_id")!r}, which is not in "videos" -- this annotation is '
                    f"silently dropped by YTVISDataset (never crashes, never trains on it)"
                )
    if orphaned_count > 20:
        errors.append(f"  ... and {orphaned_count - 20} more orphaned annotation(s)")

    annotated_video_ids = {ann["video_id"] for ann in data["annotations"]}
    unannotated = [v["id"] for v in data["videos"] if v["id"] not in annotated_video_ids]
    warnings = []
    if unannotated:
        shown = unannotated[:20]
        warnings.append(
            f"{len(unannotated)} video(s) have ZERO annotations (e.g. video id(s) {shown}"
            f"{'...' if len(unannotated) > 20 else ''}) -- may be legitimate (no reconstructable "
            f"objects in that video) or may indicate a labeling gap worth checking manually."
        )
    return errors, warnings


def _check_orphaned_frames(data: dict, frames_root: str) -> list[str]:
    """Files physically present under `frames_root` that no video's
    file_names references at all. Walks the FULL directory tree (unlike
    every other check in this script, which samples), so this is opt-in
    (--check-orphaned-frames) and can be slow on a large dataset."""
    referenced = set()
    for video in data["videos"]:
        for name in video.get("file_names", []):
            referenced.add(os.path.normpath(os.path.join(frames_root, name)))

    image_exts = (".jpg", ".jpeg", ".png", ".bmp")
    on_disk = set()
    for dirpath, _dirnames, filenames in os.walk(frames_root):
        for filename in filenames:
            if filename.lower().endswith(image_exts):
                on_disk.add(os.path.normpath(os.path.join(dirpath, filename)))

    orphaned = sorted(on_disk - referenced)
    warnings = []
    if orphaned:
        shown = orphaned[:20]
        warnings.append(
            f"{len(orphaned)} image file(s) under {frames_root} are not referenced by any "
            f"video's file_names (e.g. {shown}{'...' if len(orphaned) > 20 else ''}) -- doesn't "
            f"break training (unreferenced files are simply never read), but may indicate "
            f"frames_root has drifted out of sync with annotations.json."
        )
    return warnings


def _check_segmentations_decode(data: dict, max_videos_to_check: int) -> list[str]:
    errors = []
    videos_by_id = {v["id"]: v for v in data["videos"]}
    annotations = data["annotations"]
    sample = annotations if len(annotations) <= max_videos_to_check else random.sample(annotations, max_videos_to_check)

    for ann in sample:
        video = videos_by_id.get(ann.get("video_id"))
        if video is None:
            errors.append(f'annotation id={ann.get("id", "?")} references unknown video_id={ann.get("video_id")}')
            continue
        height, width = video["height"], video["width"]
        for frame_idx, seg in enumerate(ann.get("segmentations", [])):
            if seg is None or seg == []:
                continue
            try:
                if isinstance(seg, dict):
                    rle = seg
                    if isinstance(rle["counts"], list):
                        rle = mask_util.frPyObjects(rle, height, width)
                    mask_util.decode(rle)
                else:
                    polys = [p for p in seg if len(p) >= 6 and len(p) % 2 == 0]
                    if not polys:
                        continue
                    rles = mask_util.frPyObjects(polys, height, width)
                    mask_util.decode(mask_util.merge(rles))
            except Exception as exc:  # noqa: BLE001 -- report and continue, not fatal for the whole check
                errors.append(
                    f'annotation id={ann.get("id", "?")} frame {frame_idx}: failed to decode '
                    f"segmentation ({type(exc).__name__}: {exc})"
                )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style JSON file.")
    parser.add_argument(
        "--frames-root", required=True,
        help="Directory that video[\"file_names\"] entries are relative to (e.g. "
             "<split>/JPEGImages for YTVIS-2022, or root_path/frames for this repo's own convention).",
    )
    parser.add_argument(
        "--max-videos-to-check", type=int, default=50,
        help="Cap on how many videos/annotations to sample for the frame-existence and "
             "segmentation-decode checks (50 default) -- avoids a slow full-dataset scan just "
             "to sanity-check format compatibility.",
    )
    parser.add_argument(
        "--check-orphaned-frames", action="store_true",
        help="Also walk the full --frames-root tree to find image files no video's file_names "
             "references (see module docstring, check 6) -- off by default since it requires a "
             "full directory walk, not a sample, and can be slow on a large dataset.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    random.seed(args.seed)

    print(f"Loading {args.annotations_path} ...")
    with open(args.annotations_path) as f:
        data = json.load(f)

    print("\n=== 1. Top-level structure ===")
    structure_errors = _check_top_level_structure(data)
    if structure_errors:
        for err in structure_errors[:20]:
            print(f"  FAIL: {err}")
        if len(structure_errors) > 20:
            print(f"  ... and {len(structure_errors) - 20} more")
        print(f"\n{len(structure_errors)} structural error(s) found -- fix these before continuing "
              f"(remaining checks may be unreliable against a malformed file).")
        return
    print(f"  OK -- {len(data['videos'])} video(s), {len(data['annotations'])} annotation(s)")

    print("\n=== 2. Frame files exist on disk ===")
    frame_errors = _check_frames_exist(data, args.frames_root, args.max_videos_to_check)
    if frame_errors:
        for err in frame_errors[:20]:
            print(f"  FAIL: {err}")
        if len(frame_errors) > 20:
            print(f"  ... and {len(frame_errors) - 20} more")
    else:
        checked = min(len(data["videos"]), args.max_videos_to_check)
        print(f"  OK -- checked {checked} video(s), all first frames found under {args.frames_root}")

    print("\n=== 3. Segmentations decode cleanly ===")
    seg_errors = _check_segmentations_decode(data, args.max_videos_to_check)
    if seg_errors:
        for err in seg_errors[:20]:
            print(f"  FAIL: {err}")
        if len(seg_errors) > 20:
            print(f"  ... and {len(seg_errors) - 20} more")
    else:
        checked = min(len(data["annotations"]), args.max_videos_to_check)
        print(f"  OK -- checked {checked} annotation(s), all segmentations decoded")

    print("\n=== 4. Basic stats ===")
    category_ids = sorted({ann["category_id"] for ann in data["annotations"]})
    video_lengths = [v["length"] for v in data["videos"]]
    print(f"  videos: {len(data['videos'])}")
    print(f"  annotations: {len(data['annotations'])}")
    print(f"  distinct category_id values: {len(category_ids)} {category_ids[:20]}{'...' if len(category_ids) > 20 else ''}")
    print(f"  video length: min={min(video_lengths)} max={max(video_lengths)} "
          f"mean={sum(video_lengths) / len(video_lengths):.1f}")
    print(
        "  NOTE: category_id diversity above is informational only -- ytvis_dataloader.py forces "
        "every instance's label to 1 regardless of category_id (see its module docstring), so real "
        "category values don't need to match anything for this repo's training to work."
    )

    print("\n=== 5. Annotation <-> video cross-reference ===")
    cross_ref_errors, cross_ref_warnings = _check_annotation_video_cross_reference(data)
    if cross_ref_errors:
        for err in cross_ref_errors[:20]:
            print(f"  FAIL: {err}")
    else:
        print("  OK -- every annotation's video_id has a matching video")
    for warning in cross_ref_warnings:
        print(f"  WARN: {warning}")

    orphaned_frame_warnings = []
    if args.check_orphaned_frames:
        print("\n=== 6. Orphaned frame files ===")
        orphaned_frame_warnings = _check_orphaned_frames(data, args.frames_root)
        if orphaned_frame_warnings:
            for warning in orphaned_frame_warnings:
                print(f"  WARN: {warning}")
        else:
            print("  OK -- every file under --frames-root is referenced by some video")

    total_errors = len(structure_errors) + len(frame_errors) + len(seg_errors) + len(cross_ref_errors)
    print(f"\n{'PASS' if total_errors == 0 else 'FAIL'}: {total_errors} total error(s) found.")


if __name__ == "__main__":
    main()

