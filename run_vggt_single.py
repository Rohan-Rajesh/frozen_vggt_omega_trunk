"""
run_inference.py
=================

Run VGGT-Omega inference on a folder of video frames and save the
resulting camera poses, tokens, and depth maps.

Each run adds/overwrites one entry in the output JSON, keyed by the
input folder's final path component (e.g. "ark_42445075_clip1" for
"./input_vids/ark_42445075_clip1/"). This lets you process multiple
video clips over separate runs and accumulate all of their lightweight
results (poses, tokens) into a single JSON file.

Depth maps are large (full per-pixel arrays for every frame), so they
are NOT stored in the JSON. Instead, each video's depth and depth
confidence maps are saved to their own .npz file, one per video, and
the JSON entry stores a "depth_file" pointer to that .npz.

Output JSON structure:
    {
        "<video_key>": {
            "image_names": [...],      # input frame paths, sorted
            "extrinsics": [...],       # nested list, shape (1, N, 3, 4) or similar
            "intrinsics": [...],       # nested list, shape (1, N, 3, 3) or similar
            "camera_tokens": [...],    # nested list
            "registers": [...],        # nested list
            "depth_file": "...",       # path to this video's .npz file
        },
        "<another_video_key>": { ... }
    }

Each video's .npz file (outputs/depth/<video_key>.npz) contains:
    depth        # per-pixel depth maps, shape (1, N, H, W, 1) or similar
    depth_conf   # per-pixel depth confidence, same leading shape as depth

Usage:
    python run_inference.py <input_folder> [options]

Examples:
    # Basic usage with defaults
    python run_inference.py ./input_vids/ark_42445075_clip1/

    # Custom checkpoint, output file, and resolution
    python run_inference.py ./input_vids/ark_42445075_clip1/ \\
        --checkpoint ./weights/vggt_omega_1b_512.pt \\
        --output-json ./outputs/vggt_omega_results.json \\
        --image-resolution 512

    # Process a second clip into the same output JSON
    python run_inference.py ./input_vids/ark_42445075_clip2/ \\
        --output-json ./outputs/vggt_omega_results.json

Arguments:
    input_folder        Path to the folder containing input video frames
                         (required, positional).
    --checkpoint         Path to the model checkpoint.
                         (default: ./weights/vggt_omega_1b_512.pt)
    --output-json        Path to the JSON file to save/update with results.
                         (default: ./outputs/vggt_omega_results.json)
    --image-resolution   Resolution to resize input images to.
                         (default: 512)

Requirements:
    - A CUDA-capable GPU (the model and inputs are moved to "cuda").
    - The vggt_omega package importable on the current PYTHONPATH.

Note:
    Depth and depth confidence maps are saved as one .npz file per
    video (not combined across videos), under a "depth" subfolder next
    to the output JSON. This keeps the JSON small and fast to read/write
    regardless of how many videos you accumulate, and avoids the slow
    tensor->Python-list->JSON-text path for large per-pixel arrays.
"""

import argparse
import json
import os

import numpy as np
import torch

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run VGGT-Omega inference on a folder of video frames."
    )
    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to the folder containing the input video frames.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./weights/vggt_omega_1b_512.pt",
        help="Path to the model checkpoint.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="./outputs/vggt_omega_results.json",
        help="Path to the JSON file to save/update with results. "
        "If the file already exists, this video's results are added "
        "under its own key without overwriting other entries.",
    )
    parser.add_argument(
        "--image-resolution",
        type=int,
        default=512,
        help="Resolution to resize input images to.",
    )
    return parser.parse_args()


def tensor_to_list(tensor):
    """Convert a small torch tensor to a JSON-serializable nested list."""
    return tensor.detach().cpu().to(torch.float32).numpy().tolist()


def tensor_to_numpy(tensor):
    """Convert a torch tensor to a numpy array, preserving float32 precision.

    Used for large per-pixel tensors (depth, depth_conf) that go into a
    .npz file instead of JSON. This avoids the slow and lossy-in-practice
    tensor -> Python list -> JSON text round trip for large arrays. The
    values themselves are unchanged (still float32), so there's no loss
    of accuracy versus the previous JSON-based storage.
    """
    return tensor.detach().cpu().to(torch.float32).numpy()


def main():
    args = parse_args()

    # Strip any trailing slash so basename gives the folder name, not "".
    input_folder = os.path.normpath(args.input_folder)
    video_key = os.path.basename(input_folder)

    image_names = []
    for file_name in os.listdir(input_folder):
        full_path = os.path.join(input_folder, file_name)
        if os.path.isfile(full_path):
            image_names.append(full_path)
    image_names.sort()

    model = VGGTOmega().to("cuda").eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))

    images = load_and_preprocess_images(
        image_names, image_resolution=args.image_resolution
    ).to("cuda")

    with torch.inference_mode():
        predictions = model(images)

    extrinsics, intrinsics = encoding_to_camera(
        predictions["pose_enc"],
        predictions["images"].shape[-2:],
    )

    depth = predictions["depth"]
    depth_conf = predictions["depth_conf"]
    camera_and_register_tokens = predictions["camera_and_register_tokens"]
    camera_tokens = camera_and_register_tokens[:, :, :1]
    registers = camera_and_register_tokens[:, :, 1:]

    print("*" * 50)
    print("Extrinsics")
    print("Shape:", extrinsics.shape, "Dtype:", extrinsics.dtype)
    print(extrinsics[0, 0])  # just the first camera's extrinsic matrix
    print("*" * 50)

    print("*" * 50)
    print("Intrinsics")
    print("Shape:", intrinsics.shape, "Dtype:", intrinsics.dtype)
    print(intrinsics[0, 0])  # just the first camera's intrinsic matrix
    print("*" * 50)

    output_json_path = args.output_json
    out_dir = os.path.dirname(output_json_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Save this video's large per-pixel arrays to their own .npz file
    # (one file per video, not shared/appended across videos).
    depth_dir = os.path.join(out_dir, "depth") if out_dir else "depth"
    os.makedirs(depth_dir, exist_ok=True)
    depth_file_path = os.path.join(depth_dir, f"{video_key}.npz")

    print(f"Saving depth arrays for '{video_key}' to {depth_file_path} ...")
    np.savez(
        depth_file_path,
        depth=tensor_to_numpy(depth),
        depth_conf=tensor_to_numpy(depth_conf),
    )

    result_entry = {
        "image_names": image_names,
        "extrinsics": tensor_to_list(extrinsics),
        "intrinsics": tensor_to_list(intrinsics),
        "camera_tokens": tensor_to_list(camera_tokens),
        "registers": tensor_to_list(registers),
        "depth_file": depth_file_path,
    }

    # Load existing results (if any) so multiple videos accumulate in one file.
    # This file now only holds small tensors + a pointer to each video's
    # depth .npz, so it stays small and fast to load/save regardless of
    # how many videos have been processed.
    if os.path.exists(output_json_path):
        with open(output_json_path, "r") as f:
            try:
                all_results = json.load(f)
            except json.JSONDecodeError:
                all_results = {}
    else:
        all_results = {}

    all_results[video_key] = result_entry

    with open(output_json_path, "w") as f:
        json.dump(all_results, f)

    print(f"Saved results for '{video_key}' to {output_json_path}")
    print(f"Saved depth arrays for '{video_key}' to {depth_file_path}")


if __name__ == "__main__":
    main()
