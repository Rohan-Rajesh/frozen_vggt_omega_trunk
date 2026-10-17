"""
Standalone preprocessing script: decodes a single MP4 into individual frame
JPEGs, with no annotations.json or dataset-root structure required (unlike
extract_frames_from_mp4.py, which reconstructs frames for an ALREADY-
annotated video keyed by file_names -- use this one instead for a brand new,
unannotated video, e.g. to feed query_tracker.utils.visualize's --frames-dir
mode directly).

Writes <output-dir>/frame_000000.jpg, frame_000001.jpg, ... in decode order
(0-indexed, zero-padded to 6 digits so filenames sort correctly by name --
required by visualize.py's --frames-dir mode, which sorts by filename).

Usage:
    python -m query_tracker.utils.mp4_to_frames \
        --video-path /path/to/video.mp4 \
        --output-dir /path/to/frames_out \
        [--frame-skip 1] [--max-frames N]

--frame-skip N keeps every Nth decoded frame (default 1 = every frame) --
useful for a long video where you only want a sparser sample. --max-frames
stops after writing that many frames (default: no limit, decode to the
video's end).
"""

import argparse
import os

import cv2


def extract_frames(
    video_path: str, output_dir: str, frame_skip: int = 1, max_frames: int | None = None,
) -> int:
    """Decodes video_path sequentially, writing every frame_skip-th decoded
    frame to output_dir/frame_<decoded_index>.jpg (zero-padded to 6 digits).
    Returns the number of frames written."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    num_written = 0
    frame_idx = 0
    try:
        while max_frames is None or num_written < max_frames:
            ok, frame = cap.read()
            if not ok:
                break  # end of video
            if frame_idx % frame_skip == 0:
                out_path = os.path.join(output_dir, f"frame_{frame_idx:06d}.jpg")
                cv2.imwrite(out_path, frame)
                num_written += 1
            frame_idx += 1
    finally:
        cap.release()

    return num_written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-path", required=True, help="Path to the source MP4.")
    parser.add_argument("--output-dir", required=True, help="Directory to write frame_NNNNNN.jpg files into.")
    parser.add_argument(
        "--frame-skip", type=int, default=1,
        help="Keep every Nth decoded frame (default 1 = every frame).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Stop after writing this many frames (default: no limit).",
    )
    args = parser.parse_args()

    if args.frame_skip < 1:
        parser.error("--frame-skip must be >= 1")

    num_written = extract_frames(
        args.video_path, args.output_dir, frame_skip=args.frame_skip, max_frames=args.max_frames,
    )
    print(f"Wrote {num_written} frame(s) to {args.output_dir}/")


if __name__ == "__main__":
    main()

