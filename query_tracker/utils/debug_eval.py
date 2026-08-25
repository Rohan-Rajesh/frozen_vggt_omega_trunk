"""
Standalone debug script: runs inference on a handful of real test videos and
prints exactly what postprocess_query_predictions is keeping, BEFORE it ever
reaches YTVOSeval -- for directly inspecting why AP might be staying at 0.0
despite healthy training-time diagnostics (rolling matched-query IoU, etc.).

Usage:
    python -m query_tracker.debug_eval \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step27000.pt \
        --num-videos 8

Prints, per video:
  - how many GT tracks exist and their (approximate) pixel area per frame
  - how many queries were kept by postprocess_query_predictions, their scores
  - for each kept detection, its BEST IoU against any GT track in that video
    (computed directly, not through YTVOSeval, so there's no category_id or
    other pipeline-level indirection to second-guess)

By default this applies mask_nms (--nms-iou-threshold, see postprocess.py's
module docstring "MASK NMS") and the min-area filter (--min-area-pixels,
see postprocess.py's module docstring "MIN-AREA FILTER") the same way real
eval now does. Pass --nms-iou-threshold -1 / --min-area-pixels 0 to see the
RAW keep_threshold-filtered set with no suppression (useful for comparing
before/after on the same checkpoint).
"""

import argparse
import json

import numpy as np
import torch

from query_tracker.config import CONFIG
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.query_tracker import QueryTracker, build_dataloader_from_root, load_query_tracker_checkpoint


def mask_iou(pred_masks: np.ndarray, gt_masks: np.ndarray) -> float:
    """pred_masks, gt_masks: (T, H, W) bool. Returns a single IoU over the
    whole clip (union/intersection summed across all frames), matching
    videomt_ytvisoeval.py's own iou_seq convention."""
    intersection = np.logical_and(pred_masks, gt_masks).sum()
    union = np.logical_or(pred_masks, gt_masks).sum()
    return float(intersection / union) if union > 0 else 0.0


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-root-path", required=True)
    parser.add_argument("--vggt-checkpoint-path", required=True)
    parser.add_argument("--query-tracker-checkpoint", required=True)
    parser.add_argument("--num-videos", type=int, default=8)
    parser.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    parser.add_argument("--mask-threshold", type=float, default=CONFIG.eval.mask_threshold)
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Greedy mask-NMS IoU threshold applied after keep_threshold filtering (see "
             "postprocess.py's mask_nms). Pass a negative value to disable NMS and see every "
             "raw keep_threshold-filtered detection, matching this script's old behavior.",
    )
    parser.add_argument(
        "--min-area-pixels", type=int, default=CONFIG.eval.min_area_pixels,
        help="Discard kept detections with fewer than this many total foreground pixels "
             "(summed over all T frames), applied before NMS (see postprocess.py's "
             "mask_nms/min_area_pixels). 0 disables this filter.",
    )
    parser.add_argument("--device", default=CONFIG.eval.device)
    args = parser.parse_args()
    nms_iou_threshold = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path, patch_size=CONFIG.model.patch_size).to(device)
    state = load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()
    print(f"Loaded checkpoint from step {state.get('step', '?')}")

    with open(f"{args.test_root_path}/annotations.json") as f:
        gt_data = json.load(f)
    anns_by_video = {}
    for ann in gt_data["annotations"]:
        anns_by_video.setdefault(ann["video_id"], []).append(ann)

    dataloader = build_dataloader_from_root(
        args.test_root_path, num_frames=CONFIG.data.num_frames, batch_size=1, is_train=False,
        num_workers=0, image_resolution=CONFIG.data.image_resolution, patch_size=CONFIG.model.patch_size,
    )

    num_done = 0
    for batch in dataloader:
        if num_done >= args.num_videos:
            break
        sample = batch[0]
        video_id = sample["video_id"]
        images = sample["image"].to(device)
        patch_h = sample["height"] // CONFIG.model.patch_size
        patch_w = sample["width"] // CONFIG.model.patch_size

        outputs = model(images, patch_h, patch_w)
        mask_logits = outputs["mask_logits"][0]  # (T, Q, H_up, W_up)
        class_logits = outputs["class_logits"][0]  # (T, Q)
        T, Q, H_up, W_up = mask_logits.shape

        postprocessed = postprocess_query_predictions(
            mask_logits, class_logits, mask_threshold=args.mask_threshold, keep_threshold=args.keep_threshold,
            nms_iou_threshold=nms_iou_threshold, min_area_pixels=args.min_area_pixels,
        )
        num_kept = postprocessed["scores"].numel()

        print(f"\n=== video_id={video_id}  T={T}  mask grid={H_up}x{W_up} ===")

        gt_anns = anns_by_video.get(video_id, [])
        print(
            f"  {len(gt_anns)} total GT track(s) in annotations.json; "
            f"{sample['masks'].shape[0]} present in sampled frames {sample['frame_idx']}"
        )

        # The dataloader has already selected the exact frame indices and
        # applied the same crop/resize as the images. Downsample those aligned
        # masks exactly as criterion.py does, rather than incorrectly comparing
        # predictions against annotations' first T frames.
        sampled_gt = sample["masks"].float()  # (N, T, H_input, W_input)
        if sampled_gt.shape[0]:
            n_gt = sampled_gt.shape[0]
            gt_masks_resized = torch.nn.functional.interpolate(
                sampled_gt.reshape(n_gt * T, 1, *sampled_gt.shape[-2:]),
                size=(H_up, W_up),
                mode="nearest",
            ).reshape(n_gt, T, H_up, W_up).bool().numpy()
        else:
            gt_masks_resized = np.zeros((0, T, H_up, W_up), dtype=bool)

        if num_kept == 0:
            print(f"  KEPT 0 detections (max_class_score={postprocessed['max_class_score']:.4f}, "
                  f"keep_threshold={args.keep_threshold})")
        else:
            print(f"  KEPT {num_kept} detection(s):")
            kept_masks = postprocessed["masks"].cpu().numpy()  # (num_kept, T, H_up, W_up) bool
            for i, score in enumerate(postprocessed["scores"].tolist()):
                pred = kept_masks[i]
                best_iou = 0.0
                best_gt_idx = -1
                for gi, gt_m in enumerate(gt_masks_resized):
                    iou = mask_iou(pred, gt_m)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gi
                pred_fg_pixels = int(pred.sum())
                print(f"    detection {i}: score={score:.4f}  pred_fg_pixels(sum over {T} frames)={pred_fg_pixels}  "
                      f"best_IoU_vs_any_GT={best_iou:.4f} (GT track idx {best_gt_idx})")

        num_done += 1

    print("\nDone.")


if __name__ == "__main__":
    main()

