"""
Build a YTVIS-format annotation JSON from intermediate data.

Expected input layout:
  root/
    batch_001/
      output/
        step2_tracking/fwd_refined_masks/{video}/{video}_objects.json
        step2_tracking/fwd_refined_masks/{video}/{video}_rle.json
        vipe_poses/{video}/pose/images.npz        (optional — see "Pose data" below)
    batch_002/
      output/
        ...

Frames: either ONE FLAT directory shared across every batch (--frames-root,
e.g. frames_root/{video}/frame_*.jpg, not nested inside batch_*/output/ --
the old step1_frames/ layout no longer exists in some real pipeline runs),
OR nested inside EACH batch at a fixed relative path (--frames-subpath,
e.g. "output/curation_frames/frames" for batch_xxx/output/curation_frames/
frames/{video}/frame_*.jpg -- a different real pipeline layout seen in
practice). Exactly one of the two must be passed. Either way, per-batch
VIDEO MEMBERSHIP is driven by step2_tracking/fwd_refined_masks/ (always
genuinely per-batch), not by where frames happen to live.

Object gate, driven ENTIRELY by --objects-jsonl (a JSONL file, one row per
pipeline object, keyed by "batch_id"/"video"/"obj_id" -- "obj_id" is the
same 0-based index as {video}_objects.json's "objects" list, verified
directly against real pipeline output before relying on it). This REPLACES
the old final_3d_assets/*.glb + step4.5_completeness/json/results.json gate
entirely -- those paths are no longer read by this script at all. Each
object is classified by its objects.jsonl row's "stage_reached":

  - "judge_accepted"                      -> CATEGORY_RECONSTRUCTABLE (positive)
  - "judge_rejected" or "gated_out_step6"  -> CATEGORY_REJECTED (negative), but
        ONLY if it has a valid mask (segmentation.frames_with_mask > 0 AND
        rle_json is set) AND is not a multi-instance track (stage_reached ==
        "multi_instance" or "multi_instance_track" in gate_failures) -- a
        negative with no real mask has nothing for loss_boxes to supervise,
        and a multi-instance track's "object" isn't a single well-defined
        box in the first place.
  - anything else (e.g. "mesh_failed", no objects.jsonl row at all) -> excluded
        entirely, same as today's "skip" behavior for a gate failure.

CATEGORY_REJECTED objects get full box/mask annotation entries exactly like
CATEGORY_RECONSTRUCTABLE ones (same segmentations/areas/bboxes derivation
from the RLE tracking data) -- only category_id differs. See
ytvis_dataloader.py for how category_id maps to the per-instance
classification label consumed by criterion.py's loss_track_class.

Pose data (images.npz) -- OPTIONAL, NOT required to include a video:
  - "data":  (N, 4, 4) float32 — camera transform matrix per pose frame
  - "inds":  (N,)      int64   — original video frame index for each pose
  video_entry's "poses" field is informational only -- it is NOT read
  anywhere in ytvis_dataloader.py/criterion.py/train.py today (confirmed:
  zero references in the actual training path; VGGT-Omega's own camera
  head is likewise never invoked in this pipeline). A video with no
  vipe_poses/ at all (e.g. a synthetic/Blender pipeline with no camera-pose
  estimation step) still produces fully usable training data -- every
  frame just gets a null "poses" entry instead of a real camera transform.
  A video WITH pose data but a frame missing a matching entry in "inds"
  also gets a null pose for just that frame, same as before.

Subfolders not starting with "batch_" are ignored.
All batches are merged into a single output JSON.

Usage:
    python3 utils/build_annotations.py <root> <output_dir> --objects-jsonl <path> --frames-root <path>
    python3 utils/build_annotations.py <root> <output_dir> --objects-jsonl <path> --frames-subpath <relative_path>
    python3 utils/build_annotations.py <root> <output_dir> --objects-jsonl <path> --frames-root <path> --poses <pose_dir>

Example:
    python3 utils/build_annotations.py /data/dataset_v1 /data/annotations \
        --objects-jsonl /data/results/objects.jsonl --frames-root /data/curation_frames

    python3 utils/build_annotations.py /data/dataset_v2 /data/annotations \
        --objects-jsonl /data/results/objects.jsonl \
        --frames-subpath output/curation_frames/frames
"""

import json
import argparse
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
import pycocotools.mask as mask_util

from query_tracker.utils.objects_jsonl import (
    CATEGORY_RECONSTRUCTABLE,
    CATEGORY_REJECTED,
    load_objects_jsonl,
    object_category,
)


def rescale_rle(rle: dict, new_height: int, new_width: int) -> dict:
    orig_height, orig_width = rle["size"]
    if orig_height == new_height and orig_width == new_width:
        return rle
    mask = mask_util.decode(rle)
    resized = np.array(
        PILImage.fromarray(mask).resize((new_width, new_height), PILImage.NEAREST),
        dtype=np.uint8,
    )
    new_rle = mask_util.encode(np.asfortranarray(resized))
    new_rle["counts"] = new_rle["counts"].decode("utf-8")
    return new_rle


def has_pose_data(poses_root: Path, seq_name: str) -> bool:
    return (poses_root / seq_name / "pose" / "images.npz").exists()


def load_pose_data(poses_root: Path, seq_name: str, total_frames: int) -> dict[int, list]:
    """Load per-frame pose matrices for a video.

    If the npz inds are sequential (0, 1, ..., N-1) — meaning VIPE used its own
    input-list indices rather than original frame numbers — the N poses are
    first mapped evenly across [0, total_frames-1].

    Every original frame is then assigned its nearest keyframe pose so there are
    no gaps (no None entries in the output).

    Returns {original_frame_idx: 4x4_matrix_as_nested_list} for all frames 0..total_frames-1.
    """
    d = np.load(poses_root / seq_name / "pose" / "images.npz")
    inds = d["inds"]
    data = d["data"]
    n = len(inds)

    if list(inds) == list(range(n)):
        keyframe_positions = [round(i * (total_frames - 1) / max(n - 1, 1)) for i in range(n)]
    else:
        keyframe_positions = [int(idx) for idx in inds]

    pose_list = data.tolist()
    return {
        f: pose_list[min(range(n), key=lambda k: abs(keyframe_positions[k] - f))]
        for f in range(total_frames)
    }


def process_video(
    seq_name: str,
    frames_root: Path,
    tracking_root: Path,
    batch_id: str,
    objects_jsonl_rows: dict[tuple[str, str, int], dict],
    poses_root: Path,
    video_id: int,
    ann_id: int,
    source_tag: str = "unknown",
    trust_rle: bool = False,
) -> tuple[dict | None, list[dict], int]:
    """Process one video. Returns (video_entry, annotation_entries, next_ann_id)."""
    frames_dir = frames_root / seq_name
    tracking_dir = tracking_root / seq_name

    obj_file = tracking_dir / f"{seq_name}_objects.json"
    rle_file = tracking_dir / f"{seq_name}_rle.json"

    if not obj_file.exists() or not rle_file.exists():
        print(f"  [SKIP] {seq_name}: missing tracking files")
        return None, [], ann_id

    # Poses are NOT required -- "poses" is written into video_entry for
    # informational/future use only; it is never read anywhere in
    # ytvis_dataloader.py/criterion.py/train.py today (confirmed directly:
    # zero references). A dataset with no vipe_poses/ at all (e.g. a
    # synthetic/Blender pipeline with no camera-pose estimation step) still
    # produces fully usable training data -- it just gets a null "poses"
    # entry for every frame instead of real camera transforms.
    has_poses = has_pose_data(poses_root, seq_name)

    frame_files = sorted(f.name for f in frames_dir.iterdir() if f.suffix == ".jpg")
    if not frame_files:
        print(f"  [SKIP] {seq_name}: no frames found")
        return None, [], ann_id

    with open(obj_file) as f:
        obj_data = json.load(f)
    with open(rle_file) as f:
        rle_data = json.load(f)

    total_frames = obj_data["total_frames"]
    pose_map = load_pose_data(poses_root, seq_name, total_frames) if has_poses else {}
    object_names = obj_data["objects"]

    frame_skip = max(1, total_frames // 300)
    selected_indices = [i for i in range(total_frames) if i % frame_skip == 0]

    num_saved = len(frame_files)
    if len(selected_indices) != num_saved:
        print(
            f"  [WARN] {seq_name}: {len(selected_indices)} sampled indices "
            f"but {num_saved} saved frames — truncating to min"
        )
        n = min(len(selected_indices), num_saved)
        selected_indices = selected_indices[:n]
        frame_files = frame_files[:n]

    with PILImage.open(frames_dir / frame_files[0]) as img:
        width, height = img.size  # actual saved frame dimensions

    video_entry = {
        "id": video_id,
        "file_names": [f"{seq_name}/{fname}" for fname in frame_files],
        "height": height,
        "width": width,
        "length": len(frame_files),
        "poses": [pose_map.get(orig_idx) for orig_idx in selected_indices],
    }

    ann_entries = []
    n_reconstructable = n_rejected = n_skipped = 0

    for obj_idx, obj_name in enumerate(object_names):
        row = objects_jsonl_rows.get((batch_id, seq_name, obj_idx))
        category_id = object_category(row, trust_rle=trust_rle)
        if category_id is None:
            n_skipped += 1
            continue

        if category_id == CATEGORY_RECONSTRUCTABLE:
            n_reconstructable += 1
        else:
            n_rejected += 1

        segmentations, areas, bboxes = [], [], []
        for orig_idx in selected_indices:
            rle = rescale_rle(rle_data[orig_idx][obj_idx], height, width)
            area = float(mask_util.area(rle))
            if area == 0:
                segmentations.append(None)
                areas.append(None)
                bboxes.append(None)
            else:
                segmentations.append(rle)
                areas.append(area)
                bboxes.append(mask_util.toBbox(rle).tolist())

        ann_entries.append({
            "id": ann_id,
            "video_id": video_id,
            "category_id": category_id,
            # JOIN KEYS. Without these, an annotation cannot be traced back
            # to the pipeline row it came from, and any label other than
            # category_id becomes unreachable without a full cache rebuild.
            #
            # Measured the hard way: build_track_cache.py records
            # matched_gt as a POSITIONAL index into this video's annotation
            # list, and the loop above SKIPS objects whose object_category()
            # is None (missing row, invalid mask, multi-instance,
            # non-terminal stage). So list position != obj_idx, the offset
            # is not recoverable by counting, and nothing else here carried
            # obj_idx or the video's own name. That made relabelling an
            # existing cache for a different target impossible.
            #
            # (batch_id, video, obj_idx) is exactly the key
            # objects_jsonl.load_objects_jsonl() builds and the key the
            # joined pipeline table uses as (batch_id, video, obj_id) --
            # obj_id IS the positional obj_idx. The TARGET itself is
            # deliberately not stored: it lives in the joined table, not in
            # objects.jsonl, and copying it here would tie annotation
            # building to one particular label.
            "obj_idx": obj_idx,
            "video_name": seq_name,
            "batch_id": batch_id,
            # PROVENANCE. category_id collapses every rejection into one
            # bit, which measurement showed is lossy in a way that matters:
            # two pipelines feeding this repo reject through DIFFERENT
            # mechanisms (Nymeria 86% judge_rejected / 14% gated_out_step6;
            # the synthetic benchmark 10% / 90%), and their accept rates
            # differ 2.3x (65.2% vs 27.9%). Pooling them trains the head on
            # a target that partly encodes WHICH PIPELINE produced the row
            # -- information no box/appearance/depth feature can reveal.
            # Keeping the originating stage and source here lets a trainer
            # select a coherent label (e.g. judge_accepted vs
            # judge_rejected only) instead of the union.
            "stage_reached": (row or {}).get("stage_reached"),
            "source": source_tag,
            "iscrowd": 0,
            "segmentations": segmentations,
            "areas": areas,
            "bboxes": bboxes,
        })
        ann_id += 1

    poses_note = "" if has_poses else " (no poses)"
    print(
        f"  {seq_name}: {len(frame_files)} frames, "
        f"{n_reconstructable} reconstructable, {n_rejected} rejected (valid mask), "
        f"{n_skipped} skipped{poses_note}"
    )
    return video_entry, ann_entries, ann_id


def build_annotations(
    root: Path, output_path: Path, objects_jsonl_rows: dict[tuple[str, str, int], dict],
    frames_root: Path | None = None,
    frames_subpath: str | None = None,
    trust_rle: bool = False,
    external_poses: Path | None = None,
    source_tag: str = "unknown",
) -> None:
    """Exactly one of frames_root/frames_subpath must be set (see main()'s
    argparse for the mutual-exclusivity check -- not re-validated here).
    frames_root: one flat directory shared across every batch, looked up as
    frames_root/<video>/. frames_subpath: resolved PER-BATCH as
    batch_dir/<frames_subpath>/<video>/, for pipeline output where frames
    live inside each batch rather than in one separate shared root (see
    module docstring)."""
    output_path.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": CATEGORY_RECONSTRUCTABLE, "name": "reconstructable", "supercategory": ""},
        {"id": CATEGORY_REJECTED, "name": "rejected", "supercategory": ""},
    ]

    videos = []
    annotations = []
    video_id = 0
    ann_id = 0

    batch_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("batch_"))
    if not batch_dirs:
        print(f"[ERROR] No batch_* subdirectories found in {root}")
        return

    if frames_root is not None:
        print(f"Using frames from: {frames_root}")
    else:
        print(f"Using per-batch frames subpath: <batch_dir>/{frames_subpath}")
    if external_poses is not None:
        print(f"Using external poses from: {external_poses}")

    for batch_dir in batch_dirs:
        # objects.jsonl's "batch_id" is the batch_XXX directory's suffix
        # (e.g. "000" for batch_000) -- verified directly against real
        # pipeline output. build_dataset.py renames its OWN output batch
        # dirs (e.g. "batch_r0_000") to stay collision-free across multiple
        # --roots, which would break this join if we just stripped
        # "batch_" from the dir name -- it instead writes a ".batch_id"
        # sidecar file recording the ORIGINAL batch_id, which takes
        # priority here when present. A hand-built dataset root (no
        # build_dataset.py step) has no such file, so the plain
        # strip-the-prefix fallback still applies there.
        batch_id_file = batch_dir / ".batch_id"
        if batch_id_file.exists():
            batch_id = batch_id_file.read_text().strip()
        else:
            batch_id = batch_dir.name[len("batch_"):]

        output_dir = batch_dir / "output"
        tracking_root = output_dir / "step2_tracking" / "fwd_refined_masks"
        poses_root = external_poses if external_poses is not None else output_dir / "vipe_poses"
        batch_frames_root = frames_root if frames_root is not None else batch_dir / frames_subpath

        if not tracking_root.exists():
            print(f"[SKIP] {batch_dir.name}: missing {tracking_root}")
            continue

        print(f"\n[{batch_dir.name}]")

        # Video membership is driven by tracking output (still per-batch),
        # NOT by frames_root/frames_subpath -- see module docstring.
        seq_names = sorted(d.name for d in tracking_root.iterdir() if d.is_dir())
        for seq_name in seq_names:
            video_id += 1
            video_entry, ann_entries, ann_id = process_video(
                seq_name, batch_frames_root, tracking_root,
                batch_id, objects_jsonl_rows, poses_root, video_id, ann_id,
                source_tag, trust_rle,
            )
            if video_entry is None:
                video_id -= 1
                continue
            videos.append(video_entry)
            annotations.extend(ann_entries)

    out_file = output_path / "all_annotations.json"
    dataset = {"videos": videos, "annotations": annotations, "categories": categories}
    with open(out_file, "w") as f:
        json.dump(dataset, f)

    n_reconstructable = sum(1 for a in annotations if a["category_id"] == CATEGORY_RECONSTRUCTABLE)
    n_rejected = sum(1 for a in annotations if a["category_id"] == CATEGORY_REJECTED)
    print(
        f"\nSaved {len(videos)} videos, {len(annotations)} annotations "
        f"({n_reconstructable} reconstructable, {n_rejected} rejected) -> {out_file}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YTVIS-format annotations from batched pipeline output")
    parser.add_argument("root", help="Root folder containing batch_* subdirectories")
    parser.add_argument("output", help="Folder to write all_annotations.json into")
    parser.add_argument(
        "--objects-jsonl", required=True,
        help="Path to the pipeline's objects.jsonl (one row per object, keyed by "
             "batch_id/video/obj_id) -- the sole source of truth for the accept/reject "
             "gate. See module docstring's \"Object gate\" section.",
    )
    parser.add_argument(
        "--frames-root", default=None,
        help="Flat directory containing one subfolder per video (e.g. "
             "<frames-root>/<video>/frame_*.jpg), shared across every batch -- NOT nested "
             "inside batch_*/output/ (see module docstring). Mutually exclusive with "
             "--frames-subpath.",
    )
    parser.add_argument(
        "--frames-subpath", default=None,
        help="Use this instead of --frames-root when frames live INSIDE each batch (e.g. "
             "\"output/curation_frames/frames\" for batch_xxx/output/curation_frames/frames/"
             "<video>/frame_*.jpg) -- resolved per-batch as batch_dir/<frames-subpath>/<video>, "
             "rather than one flat directory shared across every batch. Mutually exclusive "
             "with --frames-root.",
    )
    parser.add_argument(
        "--source-tag", default=None,
        help="Short name for the pipeline that produced this root (e.g. \"nymeria\", "
             "\"synth\"), recorded on every annotation as \"source\". Needed because two "
             "pipelines' outputs get merged and they apply DIFFERENT accept standards -- "
             "measured 65.2%% vs 27.9%% accept rate, and inverted rejection mechanisms. "
             "Without it, a merged dataset cannot be split back into coherent populations. "
             "Defaults to the root directory's name.",
    )
    parser.add_argument(
        "--poses", default=None,
        help="External pose folder with structure <poses>/<video_id>/pose/images.npz. "
             "If given, overrides per-batch vipe_poses/.",
    )
    parser.add_argument(
        "--trust-rle", action="store_true",
        help="Treat any object with an rle_json path as having a mask, "
             "ignoring segmentation.frames_with_mask. Use when objects.jsonl "
             "does not record that field: without this, EVERY rejected-stage "
             "object is excluded (measured: 9166 rows, 0 with "
             "frames_with_mask, so 1786 rejected rows were dropped -- ~1226 "
             "of which carry a continuous regression target). Emptiness is "
             "still detected from the decoded masks, so a genuinely empty "
             "track yields all-None segmentations rather than a fake box. "
             "Leave OFF when the field is present and trustworthy.",
    )
    args = parser.parse_args()

    if args.trust_rle:
        print("--trust-rle: accepting any object with an rle_json path, "
              "regardless of segmentation.frames_with_mask")
    if (args.frames_root is None) == (args.frames_subpath is None):
        parser.error("Exactly one of --frames-root or --frames-subpath must be set.")

    external_poses = Path(args.poses) if args.poses else None
    objects_jsonl_rows = load_objects_jsonl(Path(args.objects_jsonl))
    print(f"Loaded {len(objects_jsonl_rows)} rows from {args.objects_jsonl}")
    build_annotations(
        Path(args.root), Path(args.output), objects_jsonl_rows,
        frames_root=Path(args.frames_root) if args.frames_root else None,
        frames_subpath=args.frames_subpath,
        external_poses=external_poses,
        source_tag=args.source_tag or Path(args.root).resolve().name,
        trust_rle=args.trust_rle,
    )


if __name__ == "__main__":
    main()

