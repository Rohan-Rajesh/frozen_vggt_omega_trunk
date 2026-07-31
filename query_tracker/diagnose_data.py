"""
Standalone diagnostic: sanity-checks a YTVIS-format dataset root by loading
real samples through the EXACT same YTVISDataset path training uses, and
reporting concrete numbers instead of a training loop's indirect symptoms
(e.g. "class_head predicts no-object for everything" could mean either
"still training" or "GT annotations are empty/misaligned/degenerate" --
this script answers that directly, from the data side).

Usage:
    python -m query_tracker.diagnose_data --root-path /path/to/train_data \\
        --num-samples 20 --save-visualizations ./diag_out

Reports, per sampled video:
    - GT instance count (0 is a red flag if this is common across the dataset)
    - Per-instance mask pixel coverage (near-0% or near-100% of the frame is
      a red flag -- suggests degenerate/misaligned masks, not real objects)
    - Whether decoded masks are literally all-zero or all-one (should never
      happen for a real instance -- would indicate broken RLE/polygon decode
      or a height/width mismatch between the JSON and the actual images)

With --save-visualizations, also writes a few frame+mask-overlay PNGs per
sampled video so you can eyeball whether masks actually align with real
objects in the frame, not just check they're statistically non-degenerate.
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image

from query_tracker.ytvis_dataloader import YTVISDataset


def _overlay_mask(image_chw: torch.Tensor, mask_hw: torch.Tensor, alpha: float = 0.5) -> Image.Image:
    """image_chw: (3, H, W) float in [0,1]. mask_hw: (H, W) uint8 {0,1}.
    Returns a PIL image with the mask drawn as a red overlay."""
    img = (image_chw.permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
    mask = mask_hw.numpy().astype(bool)
    overlay = img.copy()
    overlay[mask] = (
        (1 - alpha) * img[mask].astype(np.float32) + alpha * np.array([255, 0, 0], dtype=np.float32)
    ).astype(np.uint8)
    return Image.fromarray(overlay)


def diagnose(root_path: str, num_samples: int, save_visualizations: str | None) -> None:
    json_file = os.path.join(root_path, "annotations.json")
    image_root = os.path.join(root_path, "frames")

    dataset = YTVISDataset(json_file, image_root, is_train=False)
    total_videos = len(dataset)
    print(f"Dataset: {total_videos} videos total in {root_path}")

    if total_videos == 0:
        print("ERROR: 0 videos found -- check annotations.json's 'videos' list and root_path layout.")
        return

    indices = list(range(min(num_samples, total_videos)))
    if save_visualizations:
        os.makedirs(save_visualizations, exist_ok=True)

    zero_instance_videos = 0
    total_instances = 0
    degenerate_instances = 0
    coverage_values = []

    for idx in indices:
        sample = dataset[idx]
        video_id = sample["video_id"]
        masks = sample["masks"]  # (N, T, H, W) uint8
        images = sample["image"]  # (T, 3, H, W) float
        num_instances, num_frames, H, W = masks.shape

        if num_instances == 0:
            zero_instance_videos += 1
            print(f"  [video {video_id}] 0 GT instances")
            continue

        total_instances += num_instances
        per_instance_report = []
        for inst_idx in range(num_instances):
            inst_masks = masks[inst_idx]  # (T, H, W)
            frame_area = H * W
            coverages = [inst_masks[t].sum().item() / frame_area for t in range(num_frames)]
            present_frame_coverages = [c for c, t in zip(coverages, range(num_frames)) if inst_masks[t].any()]

            is_degenerate = False
            if not present_frame_coverages:
                is_degenerate = True
                degenerate_instances += 1
                per_instance_report.append(f"instance {inst_idx}: ALL-ZERO across all {num_frames} frames (degenerate)")
            else:
                avg_coverage = sum(present_frame_coverages) / len(present_frame_coverages)
                coverage_values.append(avg_coverage)
                flag = ""
                if avg_coverage > 0.95:
                    flag = " [RED FLAG: covers >95% of frame -- likely a bad mask, not a real object]"
                    degenerate_instances += 1
                elif avg_coverage < 0.0005:
                    flag = " [RED FLAG: covers <0.05% of frame -- likely too small/noise]"
                per_instance_report.append(
                    f"instance {inst_idx}: present in {len(present_frame_coverages)}/{num_frames} frames, "
                    f"avg coverage {avg_coverage:.2%}{flag}"
                )

        print(f"  [video {video_id}] {num_instances} GT instance(s):")
        for line in per_instance_report:
            print(f"      {line}")

        if save_visualizations:
            mid_frame = num_frames // 2
            for inst_idx in range(num_instances):
                out_path = os.path.join(save_visualizations, f"video{video_id}_instance{inst_idx}_frame{mid_frame}.png")
                _overlay_mask(images[mid_frame], masks[inst_idx, mid_frame]).save(out_path)

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Sampled {len(indices)}/{total_videos} videos")
    print(f"Videos with 0 GT instances: {zero_instance_videos}/{len(indices)} "
          f"({zero_instance_videos / len(indices):.1%})")
    print(f"Total GT instances seen: {total_instances}")
    print(f"Degenerate instances (all-zero or >95% frame coverage): {degenerate_instances}/{max(total_instances, 1)}")
    if coverage_values:
        print(f"Mask coverage: min={min(coverage_values):.2%}, "
              f"max={max(coverage_values):.2%}, "
              f"mean={sum(coverage_values) / len(coverage_values):.2%}")
    if save_visualizations:
        print(f"Saved mask-overlay visualizations to {save_visualizations}/ -- "
              f"open a few and confirm the red overlay actually covers a real object, "
              f"not empty space or the whole frame.")

    print()
    if zero_instance_videos / len(indices) > 0.5:
        print("LIKELY ISSUE: over half of sampled videos have 0 GT instances. If this "
              "matches the full dataset, the matcher never has anything to match against "
              "for most clips, and class_head correctly learning 'always no-object' would "
              "be the EXPECTED (if useless) outcome, not a training bug.")
    elif degenerate_instances / max(total_instances, 1) > 0.3:
        print("LIKELY ISSUE: a large fraction of instances are degenerate (all-zero or "
              "near-full-frame masks). Check annotations.json's height/width fields match "
              "the actual image dimensions, and that segmentations are encoded against the "
              "same resolution as file_names' images.")
    else:
        print("No obvious data-level red flags from this sample. If class_head is still "
              "collapsed, the issue is more likely training-dynamics (class imbalance, "
              "eos_coef, iteration count) than annotation encoding -- but re-run with a "
              "larger --num-samples if this sample was small, and check the saved "
              "visualizations to confirm masks visually align with real objects.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a YTVIS dataset root for annotation issues.")
    parser.add_argument("--root-path", required=True, help="Dataset root (root/annotations.json + root/frames/).")
    parser.add_argument("--num-samples", type=int, default=20, help="Number of videos to sample and inspect.")
    parser.add_argument("--save-visualizations", default=None,
        help="Optional output dir for mask-overlay PNGs (one per instance, middle frame).")
    args = parser.parse_args()
    diagnose(args.root_path, args.num_samples, args.save_visualizations)


if __name__ == "__main__":
    main()

