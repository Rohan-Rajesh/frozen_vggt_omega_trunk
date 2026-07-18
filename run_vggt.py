"""
Run VGGT-Omega inference on one video or an entire directory of videos,
distributing work across all available GPUs in parallel.

The script auto-detects the mode from --input:
  • If --input contains image files directly  → single-video mode
  • If --input contains subdirectories        → multi-video / multi-GPU mode

In multi-video mode, one persistent worker process is spawned per GPU.
Each worker loads the model ONCE, then processes all videos assigned to
it sequentially. This avoids the large overhead of reloading a 1B-param
model for every video.

Output layout:
    out_dir/
        vggt_omega_results.json        ← camera params for all videos
        depth/
            <video_key>.npz            ← depth + depth_conf per video

Output JSON structure:
    {
        "<video_key>": {
            "image_names":    [...],   # sorted input frame paths
            "extrinsics":     [...],   # (1, N, 3, 4)
            "intrinsics":     [...],   # (1, N, 3, 3)
            "camera_tokens":  [...],
            "registers":      [...],
            "depth_file":     "...",   # path to this video's .npz
        },
        ...
    }

Each .npz contains:
    depth        (1, N, H, W, 1)  float32
    depth_conf   (1, N, H, W)     float32

Skip logic:
    A video is skipped if its .npz exists AND its key is in the JSON.
    Use --override to reprocess.

Usage:
    # Single video
    python run_vggt.py --input ./frames/ark_42445075_clip1/

    # All videos in a root dir, across all GPUs
    python run_vggt.py --input ./frames/ --output ./vggt_out/

    # Custom checkpoint and resolution
    python run_vggt.py --input ./frames/ --output ./vggt_out/ \\
        --checkpoint ./weights/vggt_omega_1b_512.pt --image-resolution 512

    # Limit concurrency (useful if GPUs share memory)
    python run_vggt.py --input ./frames/ --output ./vggt_out/ --workers 2

    # Reprocess everything
    python run_vggt.py --input ./frames/ --output ./vggt_out/ --override
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import torch

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_video_dir(path: Path) -> bool:
    """True if path contains image files directly (single-video dir)."""
    return any(p.suffix.lower() in _IMAGE_EXTS for p in path.iterdir() if p.is_file())


def get_gpus() -> list[int]:
    """Return GPU indices. Prefers CUDA_VISIBLE_DEVICES, falls back to nvidia-smi."""
    import subprocess
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cuda_visible and cuda_visible not in ("", "NoDevFiles"):
        indices = [x.strip() for x in cuda_visible.split(",")]
        return [int(x) for x in indices if x.isdigit()]
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
        return [int(x.strip()) for x in result.stdout.strip().splitlines() if x.strip()]
    except Exception:
        return [0]


def update_output_json(json_path: Path, video_key: str, entry: dict,
                       lock: "mp.synchronize.Lock | None" = None) -> None:
    """Merge one video's result entry into the shared JSON, protected by a cross-process lock."""
    import contextlib
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        all_results: dict = {}
        if json_path.exists():
            try:
                with open(json_path) as f:
                    all_results = json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        all_results[video_key] = entry
        tmp = json_path.parent / f".tmp_{video_key}.json"
        with open(tmp, "w") as f:
            json.dump(all_results, f)
        tmp.replace(json_path)


# ---------------------------------------------------------------------------
# Core inference (used in both single and multi-video modes)
# ---------------------------------------------------------------------------

def _infer_video(video_dir: Path, model: torch.nn.Module,
                 image_resolution: int, depth_dir: Path) -> dict:
    """
    Run inference on one video dir using an already-loaded model.
    Saves depth NPZ. Returns the result entry dict for the JSON.
    """
    video_key = video_dir.name

    image_names = sorted(
        str(p) for p in video_dir.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )
    if not image_names:
        raise RuntimeError(f"No image files found in {video_dir}")

    print(f"  [{video_key}] Preprocessing {len(image_names)} frames ...", flush=True)
    images = load_and_preprocess_images(
        image_names, image_resolution=image_resolution
    ).to("cuda")

    print(f"  [{video_key}] Running inference ...", flush=True)
    with torch.inference_mode():
        predictions = model(images)

    extrinsics, intrinsics = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )

    depth      = predictions["depth"]
    depth_conf = predictions["depth_conf"]
    cam_reg    = predictions["camera_and_register_tokens"]
    camera_tokens = cam_reg[:, :, :1]
    registers     = cam_reg[:, :, 1:]

    depth_dir.mkdir(parents=True, exist_ok=True)
    depth_file = depth_dir / f"{video_key}.npz"
    print(f"  [{video_key}] Saving depth → {depth_file}", flush=True)
    np.savez(
        str(depth_file),
        depth=depth.detach().cpu().to(torch.float32).numpy(),
        depth_conf=depth_conf.detach().cpu().to(torch.float32).numpy(),
    )

    def to_list(t):
        return t.detach().cpu().to(torch.float32).numpy().tolist()

    return {
        "image_names":   image_names,
        "extrinsics":    to_list(extrinsics),
        "intrinsics":    to_list(intrinsics),
        "camera_tokens": to_list(camera_tokens),
        "registers":     to_list(registers),
        "depth_file":    str(depth_file),
    }


# ---------------------------------------------------------------------------
# Single-video mode
# ---------------------------------------------------------------------------

def run_single_video(video_dir: Path, checkpoint: str, image_resolution: int,
                     output_json: Path, depth_dir: Path) -> None:
    print(f"  Loading model from {checkpoint} ...", flush=True)
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))

    entry = _infer_video(video_dir, model, image_resolution, depth_dir)

    output_json.parent.mkdir(parents=True, exist_ok=True)
    update_output_json(output_json, video_dir.name, entry)
    print(f"  Saved results for '{video_dir.name}' → {output_json}", flush=True)


# ---------------------------------------------------------------------------
# Multi-video: persistent per-GPU worker
# ---------------------------------------------------------------------------

def _gpu_worker(gpu_id: int, work_queue: mp.Queue, result_queue: mp.Queue,
                checkpoint: str, image_resolution: int,
                output_json_str: str, depth_dir_str: str,
                json_lock) -> None:
    """
    Persistent worker: loads the model once on gpu_id, then drains work_queue.
    Uses json_lock to serialize the JSON read-modify-write across all workers.
    Signals completion of each video via result_queue.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    output_json = Path(output_json_str)
    depth_dir   = Path(depth_dir_str)

    print(f"  [GPU {gpu_id}] Loading model ...", flush=True)
    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    print(f"  [GPU {gpu_id}] Model ready.", flush=True)

    while True:
        item = work_queue.get()
        if item is None:           # poison pill — no more work
            break

        video_dir = Path(item)
        video_key = video_dir.name
        try:
            entry = _infer_video(video_dir, model, image_resolution, depth_dir)
            output_json.parent.mkdir(parents=True, exist_ok=True)
            update_output_json(output_json, video_key, entry, json_lock)
            result_queue.put((video_key, True, ""))
        except Exception as exc:
            result_queue.put((video_key, False, str(exc)))


def run_multi_video(input_root: Path, args: argparse.Namespace) -> None:
    output_json = Path(args.output_json)
    depth_dir   = Path(args.depth_dir)

    all_videos = sorted(d for d in input_root.iterdir() if d.is_dir())
    if not all_videos:
        print(f"[ERROR] No subdirectories found in {input_root}")
        return

    # Skip logic
    existing_keys: set[str] = set()
    if output_json.exists():
        try:
            with open(output_json) as f:
                existing_keys = set(json.load(f).keys())
        except (json.JSONDecodeError, OSError):
            pass

    def is_done(d: Path) -> bool:
        return d.name in existing_keys and (depth_dir / f"{d.name}.npz").exists()

    already_done = [d for d in all_videos if is_done(d)]
    pending = list(all_videos) if args.override else [d for d in all_videos if not is_done(d)]

    gpus = get_gpus()
    n_workers = min(args.workers if args.workers is not None else len(gpus), len(pending))

    print(f"GPUs available     : {gpus}")
    print(f"Persistent workers : {n_workers}  (model loaded once per GPU)")
    print(f"Videos total       : {len(all_videos)}")
    print(f"Already done       : {len(already_done)}" +
          (" (reprocessing — override mode)" if args.override else ""))
    print(f"To process         : {len(pending)}")
    print(f"Output JSON        : {output_json}")
    print(f"Checkpoint         : {args.checkpoint}")

    if not pending:
        print("Nothing to do.")
        return

    ctx = mp.get_context("spawn")
    work_queue   = ctx.Queue()
    result_queue = ctx.Queue()
    json_lock    = ctx.Lock()

    for video_dir in pending:
        work_queue.put(str(video_dir))
    for _ in range(n_workers):
        work_queue.put(None)       # one poison pill per worker

    workers = []
    for gpu_id in gpus[:n_workers]:
        p = ctx.Process(
            target=_gpu_worker,
            args=(gpu_id, work_queue, result_queue,
                  args.checkpoint, args.image_resolution,
                  str(output_json), str(depth_dir), json_lock),
            daemon=True,
        )
        p.start()
        workers.append(p)

    failed: list[str] = []
    n_ok = n_done = 0

    while n_done < len(pending):
        video_key, success, err = result_queue.get()
        n_done += 1
        if success:
            n_ok += 1
            print(f"  [OK]   {video_key}  ({n_done}/{len(pending)})", flush=True)
        else:
            print(f"  [FAIL] {video_key}: {err[-300:].strip()}  ({n_done}/{len(pending)})", flush=True)
            failed.append(video_key)

    for p in workers:
        p.join()

    print(f"\nDone: {n_ok}/{len(pending)} succeeded")
    if failed:
        print(f"Failed ({len(failed)}):")
        for v in failed:
            print(f"  {v}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run VGGT-Omega inference on one video or a directory of videos"
    )
    parser.add_argument("--input", required=True,
        help="Video frame dir (single-video) or root dir of video subdirs (multi-video)")
    parser.add_argument("--output", default="./vggt_out",
        help="Output root dir (default: ./vggt_out)")
    parser.add_argument("--checkpoint", default="./weights/vggt_omega_1b_512.pt",
        help="Path to VGGT-Omega checkpoint")
    parser.add_argument("--image-resolution", type=int, default=512,
        help="Input image resolution (default: 512)")
    parser.add_argument("--workers", type=int, default=None,
        help="Number of GPU workers (default: number of GPUs)")
    parser.add_argument("--override", action="store_true",
        help="Reprocess all videos even if already done")

    # Internal: set by main() before passing to run_multi_video/run_single_video
    parser.add_argument("--output-json", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--depth-dir",   default=None, help=argparse.SUPPRESS)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)

    if not input_path.is_dir():
        print(f"[ERROR] --input not found or not a directory: {input_path}")
        sys.exit(1)

    output_root = Path(args.output)
    output_json = Path(args.output_json) if args.output_json else output_root / "vggt_omega_results.json"
    depth_dir   = Path(args.depth_dir)   if args.depth_dir   else output_root / "depth"

    args.output_json = str(output_json)
    args.depth_dir   = str(depth_dir)

    if is_video_dir(input_path):
        run_single_video(input_path, args.checkpoint, args.image_resolution,
                         output_json, depth_dir)
    else:
        run_multi_video(input_path, args)


if __name__ == "__main__":
    main()
