"""
run_aggregator_probe.py
========================

Run only the VGGT-Omega aggregator (no camera/depth/text-alignment heads)
on a folder of sequential JPEG frames, and report the raw token layout
and timing. Useful for sanity-checking the aggregator on a new GPU
cluster before wiring up the full model.

Reports:
    1. Wall-clock time for the aggregator forward pass.
    2. How camera/register/patch tokens are interleaved (index ranges).
    3. Patch embedding dim (token feature size).
    4. Patch grid resolution (H_patches x W_patches) for the input images.

Usage:
    python run_aggregator_probe.py ./input_vids/ark_42445075_clip1/ \\
        --image-resolution 512
"""

import argparse
import time
from pathlib import Path

import torch

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.utils.load_fn import load_and_preprocess_images


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the VGGT-Omega aggregator alone and inspect its raw output tokens."
    )
    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to a folder of sequential JPEG frames.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=16,
        help="Patch size (default: 16).",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=1024,
        help="Aggregator embed dim (default: 1024).",
    )
    parser.add_argument(
        "--image-resolution",
        type=int,
        default=512,
        help="Resolution to resize input images to (default: 512).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (default: cuda).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional path to a full VGGT-Omega checkpoint. If given, loads the "
        "'aggregator.*' weights from it instead of using random init.",
    )
    return parser.parse_args()


def _load_aggregator_weights(aggregator: Aggregator, checkpoint_path: str) -> None:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    prefix = "aggregator."
    aggregator_state = {
        key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)
    }
    if not aggregator_state:
        raise ValueError(
            f"No keys with prefix '{prefix}' found in {checkpoint_path}; "
            "is this a full VGGT-Omega checkpoint?"
        )
    aggregator.load_state_dict(aggregator_state, strict=True)
    print(f"Loaded aggregator weights from {checkpoint_path} "
          f"({len(aggregator_state)} tensors)")


def main():
    args = parse_args()

    image_names = sorted(
        str(p) for p in Path(args.input_folder).iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if not image_names:
        raise RuntimeError(f"No image files found in {args.input_folder}")
    print(f"Found {len(image_names)} frames in {args.input_folder}")

    images = load_and_preprocess_images(
        image_names, image_resolution=args.image_resolution, patch_size=args.patch_size
    ).to(args.device)
    images = images.unsqueeze(0)  # (1, N, 3, H, W)
    _, num_frames, _, height, width = images.shape
    print(f"Preprocessed batch shape: {tuple(images.shape)} (B, N, C, H, W)")

    aggregator = Aggregator(patch_size=args.patch_size, embed_dim=args.embed_dim).to(args.device).eval()
    if args.checkpoint is not None:
        _load_aggregator_weights(aggregator, args.checkpoint)
    else:
        print("No --checkpoint given; using randomly-initialized aggregator weights "
              "(shapes/timing/token-layout are unaffected by weight values).")

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            aggregated_tokens_list, patch_token_start = aggregator(images)

        if args.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

    final_tokens = aggregated_tokens_list[-1]
    if final_tokens is None:
        raise ValueError("Aggregator did not cache the final layer.")

    batch_size, n_frames, num_tokens, embed_dim = final_tokens.shape
    num_register_tokens = patch_token_start - 1  # 1 camera token + N register tokens
    num_patch_tokens = num_tokens - patch_token_start
    patch_h = height // args.patch_size
    patch_w = width // args.patch_size

    cached_indices = [i for i, t in enumerate(aggregated_tokens_list) if t is not None]

    print()
    print("=" * 60)
    print("1. TIMING")
    print("=" * 60)
    print(f"Aggregator forward pass: {elapsed:.4f} s "
          f"({elapsed / num_frames * 1000:.2f} ms/frame)")

    print()
    print("=" * 60)
    print("2. TOKEN INTERLEAVING (per frame)")
    print("=" * 60)
    print(f"Total tokens per frame : {num_tokens}")
    print(f"  index 0                        -> camera token (1 token)")
    print(f"  index [1, {patch_token_start})".ljust(34) +
          f"-> register tokens ({num_register_tokens} tokens)")
    print(f"  index [{patch_token_start}, {num_tokens})".ljust(34) +
          f"-> patch tokens ({num_patch_tokens} tokens)")
    print(f"patch_token_start (from aggregator) = {patch_token_start}")
    print(f"Layers cached (non-None in aggregated_tokens_list): {cached_indices} "
          f"of {len(aggregated_tokens_list)} total")
    print(f"Cached-layer feature dim = {embed_dim} "
          f"(= 2 x embed_dim, frame-block + inter-frame-block concat)")

    print()
    print("=" * 60)
    print("3. PATCH EMBEDDING DIM")
    print("=" * 60)
    print(f"Aggregator embed_dim (single-stream) = {args.embed_dim}")
    print(f"Cached token feature dim (doubled)   = {embed_dim}")

    print()
    print("=" * 60)
    print("4. PATCH GRID RESOLUTION")
    print("=" * 60)
    print(f"Input image size   : {height} x {width} (H x W)")
    print(f"Patch size         : {args.patch_size}")
    print(f"Patch grid         : {patch_h} x {patch_w} (H_patches x W_patches) "
          f"= {patch_h * patch_w} patches/frame")
    print(f"Check              : {patch_h * patch_w} + {num_register_tokens + 1} "
          f"= {patch_h * patch_w + num_register_tokens + 1} "
          f"({'matches' if patch_h * patch_w + num_register_tokens + 1 == num_tokens else 'MISMATCH'} "
          f"total tokens per frame)")

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"batch_size={batch_size}, num_frames={n_frames}, "
          f"num_tokens={num_tokens}, embed_dim={embed_dim}")


if __name__ == "__main__":
    main()
