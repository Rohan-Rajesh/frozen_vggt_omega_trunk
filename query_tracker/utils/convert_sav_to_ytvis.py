"""
Standalone preprocessing script: converts SA-V (Segment Anything Video,
Meta) per-video annotation JSONs into this repo's YTVIS-style
annotations.json, so SA-V's large-scale, REAL temporal masklet tracking
data can be used to train query_head (both mask branch and tracking
competence -- unlike the LVIS conversion, which only ever produced
length=1 "videos" with no real motion, SA-V gives genuine multi-frame
tracked objects).

SOURCE FORMAT (SA-V's per-video annotation JSON; one file per video, either
"manual" or "auto" masklets -- see SA-V's own docs for the full field list)
-----------------------------------------------------------------------
  "video_id": str
  "video_frame_count": float64      -- total REAL decoded frames in the MP4
                                        (native fps, typically 24fps)
  "masklet": List[List[Dict]]       -- outer = ANNOTATED frames (SA-V
                                        annotates at 6fps, i.e. every ~4th
                                        real frame -- NOT every real frame),
                                        inner = one COCO RLE dict per object
                                        visible in that annotated frame
  "masklet_id": List[int]           -- one id per object (matches "masklet"'s
                                        inner-list position)
  "masklet_num": int                -- number of objects (== len(masklet_id)
                                        == len(masklet[any frame]))

WHY THE FRAME-INDEX MAPPING NEEDS SPECIAL HANDLING
-----------------------------------------------------------------------
Every other converter in this repo (merge_categories.py, LVIS) assumed
file_names[i] corresponds to the i-th REAL decoded frame of the source
video -- true for densely-annotated data, but SA-V only annotates every
~4th real frame (6fps annotation rate against a ~24fps source video), so
masklet[i] is NOT frame i of the real video, it's annotated-frame i, which
maps to real frame i * stride (stride derived from
video_frame_count / len(masklet), rounded, rather than hardcoded to 4, in
case a given video's fps ratio differs slightly).

This script writes file_names[i] as "<video_id>/frame_<REAL_INDEX>.jpg"
(REAL_INDEX = i * stride) AND a parallel "source_frame_indices" list with
the same REAL_INDEX values, on each video entry (see
extract_frames_from_mp4.py's extract_video_frames docstring for how that
field is consumed -- it's the mechanism that makes a subsequent
`python -m query_tracker.utils.extract_frames_from_mp4` pull the CORRECT
sparse real frames out of the source MP4, rather than assuming file_names
position N == the Nth decoded frame). ytvis_dataloader.py itself doesn't
need REAL_INDEX for anything -- it only ever reads file_names/segmentations
positionally -- so "source_frame_indices" is otherwise inert extra metadata
that training ignores, purely a frame-extraction detail.

MASKLET_TYPE (manual vs auto): pass --masklet-type manual (default) or
--masklet-type auto to select which annotation file to read; if a video
directory has only one type present, that one is used regardless of this
flag (with a note printed), rather than failing.

Usage (single video annotation file):
    python -m query_tracker.utils.convert_sav_to_ytvis \
        --sav-annotations-root /path/to/sav_batch_dir \
        --output-path /path/to/train_root/annotations.json \
        [--masklet-type manual]

--sav-annotations-root should contain one JSON per video (SA-V's own
per-video export layout, e.g. "<video_id>_manual.json" /
"<video_id>_auto.json" -- adjust --manual-suffix/--auto-suffix if your
download uses different filenames). Run once per downloaded batch (or
point --sav-annotations-root at a merged directory across all 5 batches),
merging outputs afterward isn't needed if you run against a merged
directory directly.

Does NOT extract frame JPEGs -- run extract_frames_from_mp4.py afterward
against this script's output (after moving every batch's MP4s into one
--mp4-root, matching video_id.mp4 naming, as you're already doing).
"""

import argparse
import glob
import json
import os


def _masklet_frame_stride(video_frame_count: float, num_annotated_frames: int) -> int:
    """Real-frame stride between consecutive annotated frames, derived from
    the data (not hardcoded to 4) so this stays correct even if a video's
    real fps ratio isn't exactly 24/6. Falls back to 1 if num_annotated_frames
    <= 1 (nothing to derive a stride from)."""
    if num_annotated_frames <= 1:
        return 1
    stride = round(video_frame_count / num_annotated_frames)
    return max(stride, 1)


def convert_sav_video(data: dict, video_id: int) -> tuple[dict, list[dict]]:
    """Converts one SA-V per-video annotation dict into (video_entry,
    annotation_entries) in this repo's YTVIS-style schema. video_id is the
    NUMERIC id to assign (this repo's schema wants an int; SA-V's own
    "video_id" field is a string, kept only as the folder/file_names name)."""
    masklet = data["masklet"]  # List[List[RLE dict]]: [frame][object]
    masklet_ids = data["masklet_id"]
    num_objects = data["masklet_num"]
    video_name = data["video_id"]  # SA-V's string id, used as the folder name
    frame_count = int(data["video_frame_count"])
    num_annotated_frames = len(masklet)

    stride = _masklet_frame_stride(frame_count, num_annotated_frames)
    real_indices = [i * stride for i in range(num_annotated_frames)]
    file_names = [f"{video_name}/frame_{idx:06d}.jpg" for idx in real_indices]

    video_entry = {
        "id": video_id,
        "file_names": file_names,
        "source_frame_indices": real_indices,
        "height": int(data["video_height"]),
        "width": int(data["video_width"]),
        "length": num_annotated_frames,
    }

    annotation_entries = []
    next_ann_id_suffix = 0
    for obj_idx in range(num_objects):
        segmentations = [frame_masks[obj_idx] for frame_masks in masklet]
        annotation_entries.append({
            "id": video_id * 1000 + next_ann_id_suffix,
            "video_id": video_id,
            "category_id": 1,  # SA-V has no category taxonomy; forced to 1 (ignored by training anyway)
            "segmentations": segmentations,
        })
        next_ann_id_suffix += 1

    return video_entry, annotation_entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sav-annotations-root", required=True,
        help="Directory containing one SA-V per-video annotation JSON per file.",
    )
    parser.add_argument("--output-path", required=True, help="Where to write the converted YTVIS-style JSON.")
    parser.add_argument(
        "--masklet-type", choices=["manual", "auto"], default="manual",
        help="Prefer manual masklets (higher quality, default) or auto. If only one type is "
             "present for a given video, that one is used regardless, with a note printed.",
    )
    parser.add_argument(
        "--manual-suffix", default="_manual.json",
        help="Filename suffix identifying a manual-annotation file (default '_manual.json').",
    )
    parser.add_argument(
        "--auto-suffix", default="_auto.json",
        help="Filename suffix identifying an auto-annotation file (default '_auto.json').",
    )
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

    if fallback_only_paths:
        print(f"NOTE: {len(fallback_only_paths)} video(s) have only {args.masklet_type == 'manual' and 'auto' or 'manual'} "
              f"annotations available (no {preferred_suffix} file found) -- using those instead.")

    all_paths = preferred_paths + fallback_only_paths
    if not all_paths:
        raise FileNotFoundError(
            f"No SA-V annotation files found under {args.sav_annotations_root} matching "
            f"*{preferred_suffix} or *{fallback_suffix}"
        )

    videos = []
    annotations = []
    total_objects = 0

    for next_id, path in enumerate(all_paths):
        with open(path) as f:
            data = json.load(f)
        video_entry, annotation_entries = convert_sav_video(data, video_id=next_id)
        videos.append(video_entry)
        annotations.extend(annotation_entries)
        total_objects += len(annotation_entries)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump({"videos": videos, "annotations": annotations, "categories": [{"id": 1, "name": "object"}]}, f)

    print(f"Converted {len(videos)} video(s) / {total_objects} annotation(s) (total masklet-objects across all videos)")
    print(f"Wrote {args.output_path}")
    print(
        "\nNext step: run extract_frames_from_mp4.py against this output to pull the correct "
        "(sparse, strided) real frames out of each source MP4 -- e.g.:\n"
        f"  python -m query_tracker.utils.extract_frames_from_mp4 \\\n"
        f"      --annotations-path {args.output_path} \\\n"
        f"      --mp4-root /path/to/merged/mp4s \\\n"
        f"      --output-dir /path/to/train_root/frames"
    )


if __name__ == "__main__":
    main()

