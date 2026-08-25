"""
Standalone preprocessing script: reconstructs a YTVIS-style annotations.json's
required frame JPEGs directly from source MP4s, for cases where the original
frame-wise JPEGs are gone but the source videos were re-downloaded (see
list_video_ids.py's docstring for how a video's string ID/folder name is
derived from file_names[0]).

WHY THIS WORKS
-----------------------------------------------------------------------
Each video's file_names LIST POSITION (not any number parsed out of the
filename itself -- real annotation filenames vary in convention, e.g. plain
"00005.jpg" vs "frame_000005.jpg") is, in order, the exact source frame
index each annotation position corresponds to -- ytvis_dataloader.py and
every other tool in this repo only care that frames/<video_name>/<the same
file_names[i] basename> exists on disk and lines up positionally with
annotations[i]["segmentations"][t]. So reconstructing frames only requires
decoding each video's MP4 sequentially and writing out its Nth decoded
frame under the SAME relative path used by file_names[N] -- no knowledge of
timestamps, the original extraction tool, or filename convention is
needed, and nothing about annotation quality is affected (this script
writes frames, never touches segmentations).

This assumes frames were originally extracted by sequential decode order
(frame index N = the Nth frame yielded by decoding the MP4 from the start,
0-indexed) -- true of essentially every frame-extraction pipeline (ffmpeg
image sequence export, cv2.VideoCapture reads, etc.) unless the MP4 was
re-encoded in a way that changed its frame count/order (dropped/duplicated
frames, different fps). Since mask quality is not a concern for this use
case (unblocking a class-head-only fine-tune, not re-validating mask
sharpness), a source video that's frame-accurate up to a few frames of
drift is fine; a source video with a substantially different frame COUNT
than what the annotations expect is not (see the per-video frame-count
mismatch warning below).

MP4-to-video matching: expects one MP4 per video under --mp4-root, named
exactly "<video_name>.mp4" where <video_name> is the video's folder name in
file_names (i.e. the same string list_video_ids.py extracts). A video whose
MP4 isn't found is skipped with a warning, not a hard failure, so a partial
--mp4-root (e.g. only some videos re-downloaded so far) still works.

Usage:
    python -m query_tracker.utils.extract_frames_from_mp4 \
        --annotations-path /path/to/annotations.json \
        --mp4-root /path/to/mp4s \
        --output-dir /path/to/train_root/frames
"""

import argparse
import json
import os

import cv2

from query_tracker.utils.list_video_ids import video_name_from_file_names


def extract_video_frames(
    mp4_path: str, file_names: list[str], output_video_dir: str,
    source_frame_indices: list[int] | None = None,
) -> tuple[int, int]:
    """Decodes mp4_path sequentially and writes out exactly the requested
    source frame indices, each to output_video_dir/<the corresponding
    file_names basename>. Returns (num_written, num_missing) -- num_missing
    counts requested indices past the end of the decoded video (a
    frame-count mismatch between the MP4 and what the annotations expect).

    source_frame_indices: the REAL decoded-frame index each file_names[i]
    corresponds to, one per file_names entry, same length and order as
    file_names. Defaults to range(len(file_names)) (source frame index ==
    list position) -- correct whenever a video's frames were annotated
    densely (one entry per real decoded frame, this repo's original
    convention, and every YTVIS-style dataset used so far). Pass an
    explicit sparse/strided list for datasets annotated at a lower fps than
    the source video's native fps (e.g. SA-V: masklets are annotated every
    ~4th real frame -- see convert_sav_to_ytvis.py, which sets file_names[i]
    to a frame_<REAL_INDEX>.jpg name while source_frame_indices[i] carries
    that same REAL_INDEX explicitly, since ytvis_dataloader.py/every other
    tool in this repo only ever reads file_names by list position and has
    no other way to recover the real source index)."""
    os.makedirs(output_video_dir, exist_ok=True)
    if source_frame_indices is None:
        source_frame_indices = list(range(len(file_names)))
    if len(source_frame_indices) != len(file_names):
        raise ValueError(
            f"source_frame_indices has {len(source_frame_indices)} entries but file_names has "
            f"{len(file_names)} -- must be the same length and order."
        )

    # wanted must be strictly increasing for the single sequential decode
    # pass below -- sort once, up front, and remember original positions so
    # output basenames still land correctly regardless of input order.
    order = sorted(range(len(source_frame_indices)), key=lambda i: source_frame_indices[i])
    wanted = [source_frame_indices[i] for i in order]
    basename_by_wanted_pos = {pos: os.path.basename(file_names[i]) for pos, i in enumerate(order)}

    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path}")

    num_written = 0
    wanted_ptr = 0
    frame_idx = 0
    try:
        while wanted_ptr < len(wanted):
            ok, frame = cap.read()
            if not ok:
                break  # ran out of decoded frames before satisfying all wanted indices
            if frame_idx == wanted[wanted_ptr]:
                out_path = os.path.join(output_video_dir, basename_by_wanted_pos[wanted_ptr])
                cv2.imwrite(out_path, frame)
                num_written += 1
                wanted_ptr += 1
            frame_idx += 1
    finally:
        cap.release()

    num_missing = len(wanted) - num_written
    return num_written, num_missing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-path", required=True, help="Path to a YTVIS-style annotations.json.")
    parser.add_argument(
        "--mp4-root", required=True,
        help="Directory containing one MP4 per video, named <video_name>.mp4 (video_name = the "
             "video's file_names[0] folder name, see list_video_ids.py).",
    )
    parser.add_argument(
        "--output-dir", required=True,
        help="Frames root to write to -- frames land at <output-dir>/<video_name>/<basename>, "
             "matching file_names exactly (point this at your dataset root's frames/ directory).",
    )
    parser.add_argument(
        "--video-id", type=int, default=None,
        help="Only process this video id (annotations.json's numeric video id, not the string "
             "name). Default: process every video.",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip a video entirely if every one of its file_names basenames already exists "
             "under its output directory -- lets an interrupted run (SIGTERM, lost SLURM "
             "allocation, etc.) be resumed by just re-running the same command, instead of "
             "re-decoding every already-completed video from scratch. A video with SOME but not "
             "all frames present (a run interrupted mid-video) is still fully reprocessed, since "
             "there's no cheaper way to fill in just the missing frames from a single sequential "
             "decode pass.",
    )
    args = parser.parse_args()

    with open(args.annotations_path) as f:
        data = json.load(f)

    videos = data["videos"]
    if args.video_id is not None:
        videos = [v for v in videos if v["id"] == args.video_id]
        if not videos:
            raise ValueError(f"video_id {args.video_id} not found in {args.annotations_path}")

    os.makedirs(args.output_dir, exist_ok=True)

    num_processed = 0
    num_skipped_missing_mp4 = 0
    num_skipped_already_done = 0
    num_videos_with_missing_frames = 0

    for video in videos:
        video_name = video_name_from_file_names(video["file_names"])
        output_video_dir = os.path.join(args.output_dir, video_name)

        if args.skip_existing:
            all_present = all(
                os.path.isfile(os.path.join(output_video_dir, os.path.basename(fn)))
                for fn in video["file_names"]
            )
            if all_present:
                num_skipped_already_done += 1
                continue

        mp4_path = os.path.join(args.mp4_root, f"{video_name}.mp4")
        if not os.path.isfile(mp4_path):
            print(f"video={video_name}: WARNING no MP4 found at {mp4_path}, skipping")
            num_skipped_missing_mp4 += 1
            continue

        # Optional per-video "source_frame_indices" (written by e.g.
        # convert_sav_to_ytvis.py for sparsely-annotated datasets) -- see
        # extract_video_frames's docstring for why this differs from plain
        # list-position indexing for datasets like SA-V.
        num_written, num_missing = extract_video_frames(
            mp4_path, video["file_names"], output_video_dir,
            source_frame_indices=video.get("source_frame_indices"),
        )
        num_processed += 1
        status = "OK" if num_missing == 0 else f"WARNING {num_missing} frame(s) missing"
        print(f"video={video_name}: wrote {num_written} frame(s) to {output_video_dir}/ ({status})")
        if num_missing > 0:
            num_videos_with_missing_frames += 1
            print(
                f"  video={video_name}'s MP4 decoded fewer frames than the annotations expect -- "
                f"likely a re-encode that changed frame count/fps. Frame-index alignment for the "
                f"missing frames could not be reconstructed."
            )

    print(
        f"\nDone. Processed {num_processed} video(s), skipped {num_skipped_missing_mp4} "
        f"(no MP4 found), {num_skipped_already_done} (already complete, --skip-existing), "
        f"{num_videos_with_missing_frames} video(s) had missing frames."
    )


if __name__ == "__main__":
    main()

