"""
Standalone visualization script: picks random videos from a YTVIS-style
test_root, runs WINDOWED inference over ALL of each video's real frames (no
fixed clip length is imposed by the dataloader, but see "WINDOWED INFERENCE"
below for why a single unbounded forward pass is still avoided), and saves
the result with kept detections' masks overlaid -- either as a directory of
per-frame PNGs or a single stitched MP4.

Usage:
    python -m query_tracker.utils.visualize \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./viz_out \
        --num-videos 4 [--window-size 5] [--as-video --fps 2] [--seed 0]

Or, to run inference on a single arbitrary directory of frames (no
annotations.json/dataset root needed -- e.g. a directory you populated
yourself via extract_frames_from_mp4.py, or any other frame sequence),
pass --frames-dir instead of --test-root-path: every image file directly
under that directory (sorted by filename) is treated as one video's
frames, in order. --show-gt and --num-videos/--seed (video SELECTION, not
applicable to a single fixed directory) are ignored/invalid in this mode.

    python -m query_tracker.utils.visualize \
        --frames-dir /path/to/some/frames \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_out/query_tracker_step60000.pt \
        --output-dir ./viz_out


WINDOWED INFERENCE
-----------------------------------------------------------------------
QueryHead's frame-to-frame recurrence (fuse_queries/prev_output_queries,
see query_head.py) was only ever trained on CONFIG.data.num_frames-length
clips (5 by default -- see ytvis_dataloader.py's fixed-length sampling).
Running one single forward() call over an entire long video (e.g. 400
frames) would unroll that recurrence far outside its trained regime, with
unknown drift/degradation over the course of the clip.

Simply splitting calls while carrying `output_queries` does NOT solve this:
the recurrent state still crosses every boundary and is mathematically one
302-frame recurrence. Instead, this script uses overlapping windows of
--window-size and resets query state for every window. Window-local
detections are associated into persistent tracks with Hungarian matching
on mask IoU over the --window-overlap shared frames. This keeps every
recurrent unroll within its trained horizon while preserving identity
explicitly rather than assuming a query slot stays stable indefinitely.

Deliberately does NOT use YTVISDataset/build_dataloader_from_root -- those
are training-oriented (YTVISDataset.__getitem__ always pads/truncates to a
FIXED CONFIG.data.num_frames per clip, since that's what fixed-size
gradient-accumulation training needs, and provides no way to chain state
across separate calls). This script instead:
  1. Reads test_root/annotations.json directly, picks `--num-videos` random
     video entries (seeded by --seed for reproducibility).
  2. Loads and preprocesses EVERY real frame of each picked video via
     vggt_omega.utils.load_fn.load_and_preprocess_images -- the same
     standalone preprocessing VGGT-Omega inference uses outside training
     (identical crop/resize math to ytvis_dataloader.py, just not routed
     through a fixed-length Dataset).
  3. Runs one reset QueryTracker forward() call per overlapping window,
     postprocesses each window independently, and associates detections
     across shared frames. Overlapping logits are averaged and tracks seen
     in too few windows can be discarded as temporal flicker.

Ground-truth masks are NOT drawn (this script has no notion of which GT
track is which once frame count is decoupled from the dataloader's fixed
window) -- only predicted, kept detections. Use debug_eval.py for GT-IoU
numbers.
"""

import argparse
import json
import os
import random
import shutil
import subprocess

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from query_tracker.config import CONFIG
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.ytvis_dataloader import _aspect_ratio_crop_box, _decode_segmentation, _resize_masks
from vggt_omega.utils.load_fn import load_and_preprocess_images

_COLORS = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0),
    (175, 82, 222), (255, 214, 10), (90, 200, 250), (255, 45, 85),
]
_GT_COLOR = (255, 255, 255)  # white outline, visually distinct from any predicted-mask fill color


def _load_gt_masks(video: dict, annotations: list[dict], target_h: int, target_w: int) -> np.ndarray:
    """video: one entry from annotations.json's "videos" list. annotations:
    every annotation dict for this video_id (unfiltered order/count -- each
    is one GT track). Returns (num_gt_tracks, T_full, target_h, target_w)
    bool, decoded/cropped/resized identically to how a frame at (target_h,
    target_w) would be -- reusing ytvis_dataloader.py's own private helpers
    (_decode_segmentation/_aspect_ratio_crop_box/_resize_masks) rather than
    reimplementing that crop/resize math, so GT stays pixel-aligned with
    the SAME preprocessing load_and_preprocess_images applied to the actual
    frames passed into the model. T_full is every real frame in the video
    (annotations.json's per-annotation "segmentations" list, one entry per
    frame, null where the track is absent) -- NOT resampled/padded the way
    YTVISDataset would for a fixed training clip length.
    """
    raw_h, raw_w = video["height"], video["width"]
    crop_box = _aspect_ratio_crop_box(raw_w, raw_h)

    tracks = []
    for ann in annotations:
        frame_masks = np.stack(
            [_decode_segmentation(seg, raw_h, raw_w) for seg in ann["segmentations"]], axis=0
        )  # (T_full, raw_h, raw_w)
        tracks.append(_resize_masks(frame_masks, crop_box, target_h, target_w))

    if not tracks:
        return np.zeros((0, 0, target_h, target_w), dtype=bool)
    return np.stack(tracks, axis=0).astype(bool)  # (num_gt_tracks, T_full, target_h, target_w)


def _draw_gt_outlines(image: Image.Image, gt_masks: np.ndarray) -> Image.Image:
    """image: RGB PIL Image. gt_masks: (num_gt_tracks, H, W) bool, already
    resized to image's (H, W). Draws each GT track's boundary as a white
    outline (via cv2.findContours) -- deliberately an OUTLINE, not a filled
    alpha blend like predicted masks (_overlay_masks), so GT stays visually
    distinguishable even where it overlaps a predicted mask's fill."""
    rgb = np.array(image)
    for track_mask in gt_masks:
        if not track_mask.any():
            continue
        contours, _ = cv2.findContours(
            track_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(rgb, contours, -1, _GT_COLOR, thickness=2)
    return Image.fromarray(rgb, mode="RGB")


def _overlay_masks(frame_chw: torch.Tensor, masks: np.ndarray, scores: list[float]) -> Image.Image:
    """frame_chw: (3, H, W) float in [0, 1]. masks: (num_kept, H, W) bool,
    already resized to the frame's (H, W). Returns an RGB PIL Image with
    each mask alpha-blended in a distinct color and its score labeled near
    the mask's top-left foreground pixel."""
    frame_uint8 = (frame_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    base = Image.fromarray(frame_uint8, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for i, mask in enumerate(masks):
        color = _COLORS[i % len(_COLORS)]
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        mask_img = Image.fromarray((mask * 120).astype(np.uint8), mode="L")
        color_layer = Image.new("RGBA", base.size, color + (0,))
        color_layer.putalpha(mask_img)
        overlay = Image.alpha_composite(overlay, color_layer)

        draw = ImageDraw.Draw(overlay)
        label = f"{scores[i]:.2f}"
        label_pos = (int(xs.min()), max(int(ys.min()) - 12, 0))
        draw.rectangle(
            [label_pos, (label_pos[0] + 7 * len(label), label_pos[1] + 11)], fill=color + (200,)
        )
        draw.text(label_pos, label, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def _refine_selected_masks(
    mask_logits: torch.Tensor,
    query_indices: torch.Tensor,
    output_size: tuple[int, int],
    mask_threshold: float,
    min_component_pixels: int,
) -> np.ndarray:
    """Create full-resolution masks for already-selected query slots.

    Logits are bilinearly upsampled before thresholding, which gives smoother
    boundaries than nearest-neighbor upsampling an already-binary 128x128
    mask. Small disconnected components are then removed independently per
    query/frame to suppress isolated mask fragments without merging queries.
    """
    num_frames = mask_logits.shape[0]
    num_kept = query_indices.numel()
    if num_kept == 0:
        return np.zeros((0, num_frames, *output_size), dtype=bool)

    selected = mask_logits[:, query_indices].permute(1, 0, 2, 3)  # (N, T, H, W)
    upsampled_logits = torch.nn.functional.interpolate(
        selected.reshape(num_kept * num_frames, 1, *selected.shape[-2:]),
        size=output_size,
        mode="bilinear",
        align_corners=False,
    ).reshape(num_kept, num_frames, *output_size)
    masks = (upsampled_logits.sigmoid() > mask_threshold).cpu().numpy()

    if min_component_pixels <= 0:
        return masks

    cleaned = np.zeros_like(masks)
    for detection_idx in range(num_kept):
        for frame_idx in range(num_frames):
            frame_mask = masks[detection_idx, frame_idx].astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                frame_mask, connectivity=8
            )
            for component_idx in range(1, num_labels):
                if stats[component_idx, cv2.CC_STAT_AREA] >= min_component_pixels:
                    cleaned[detection_idx, frame_idx] |= labels == component_idx
    return cleaned


def _write_video(frames: list[Image.Image], out_path: str, fps: float) -> None:
    """Write an MP4, preferring broadly compatible H.264/yuv420p via FFmpeg.

    OpenCV's `mp4v` output can decode as green macroblock patterns in some
    browsers/Quick Look players even though the source PNG frames are valid.
    FFmpeg's libx264 + yuv420p combination avoids that compatibility issue.
    """
    width, height = frames[0].size
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        command = [
            ffmpeg, "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s:v", f"{width}x{height}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-an",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            out_path,
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert process.stdin is not None
        assert process.stderr is not None
        try:
            for frame in frames:
                rgb = np.ascontiguousarray(np.asarray(frame.convert("RGB"), dtype=np.uint8))
                process.stdin.write(rgb.tobytes())
            process.stdin.close()
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            return_code = process.wait()
        except BrokenPipeError:
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            return_code = process.wait()
        if return_code == 0:
            return
        print(
            f"  WARNING: FFmpeg H.264 encoding failed (exit {return_code}); "
            f"falling back to OpenCV mp4v. FFmpeg output:\n{stderr[-2000:]}",
            flush=True,
        )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(
            "Could not open an MP4 encoder. Install FFmpeg with libx264 support "
            "or use per-frame PNG output."
        )
    try:
        for frame in frames:
            rgb = np.ascontiguousarray(np.asarray(frame.convert("RGB"), dtype=np.uint8))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


@torch.no_grad()
def _run_windowed_inference(
    model: QueryTracker,
    images: torch.Tensor,
    patch_h: int,
    patch_w: int,
    window_size: int,
    window_overlap: int,
    mask_threshold: float,
    keep_threshold: float,
    nms_iou_threshold: float | None,
    min_area_pixels: int,
    track_match_iou: float,
    query_slot_bonus: float,
    query_slot_min_iou: float,
    min_track_windows: int,
    verbose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run reset, overlapping windows and associate detections by overlap IoU.

    Query recurrence is reset for every window, so it never extends beyond
    the clip length used during training. Consecutive windows share
    `window_overlap` frames; Hungarian matching on those shared masks maps
    each window-local query to a persistent full-video track. Overlapping
    logits are averaged. Tracks seen in fewer than `min_track_windows`
    windows are discarded as transient flicker.

    Returns:
        track_logits: (T, num_tracks, H, W), with background logits where a
            track was not observed.
        track_scores: (num_tracks,), mean window classifier score.
    """
    num_frames = images.shape[0]
    if not 0 <= window_overlap < window_size:
        raise ValueError("window_overlap must satisfy 0 <= overlap < window_size")
    stride = window_size - window_overlap
    if num_frames <= window_size:
        starts = [0]
    else:
        last_start = num_frames - window_size
        starts = list(range(0, last_start + 1, stride))
        if starts[-1] != last_start:
            starts.append(last_start)

    # Sparse CPU storage avoids allocating T*H*W for every short-lived
    # candidate before min_track_windows filtering.
    tracks: list[dict] = []
    mask_h = mask_w = None

    for window_idx, start in enumerate(starts):
        window = images[start : start + window_size]
        # Deliberately reset recurrent state at every window.
        outputs = model(window, patch_h, patch_w, initial_output_queries=None)
        window_mask_logits = outputs["mask_logits"][0]  # (T_window, Q, H_up, W_up)
        window_class_logits = outputs["class_logits"][0]  # (T_window, Q)
        mask_h, mask_w = window_mask_logits.shape[-2:]

        local = postprocess_query_predictions(
            window_mask_logits,
            window_class_logits,
            mask_threshold=mask_threshold,
            keep_threshold=keep_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_area_pixels=min_area_pixels,
        )
        local_scores = local["scores"].detach().cpu()
        local_masks = local["masks"].detach().cpu()  # (K, T_window, H, W)
        local_query_indices = local["query_indices"].detach().cpu()
        local_logits = (
            window_mask_logits[:, local["query_indices"]]
            .permute(1, 0, 2, 3)
            .detach()
            .float()
            .cpu()
        )
        frame_ids = list(range(start, start + window.shape[0]))

        # Tracks with predictions on at least one shared frame are eligible
        # for one-to-one matching against this window's local detections.
        candidate_track_ids = [
            track_id
            for track_id, track in enumerate(tracks)
            if any(frame_id in track["logit_sums"] for frame_id in frame_ids)
        ]
        ious = np.zeros((len(candidate_track_ids), len(local_scores)), dtype=np.float32)
        slot_agreement = np.zeros_like(ious, dtype=bool)
        for candidate_row, track_id in enumerate(candidate_track_ids):
            track = tracks[track_id]
            dominant_query_slot = max(
                track["query_slot_counts"], key=track["query_slot_counts"].get
            )
            shared_ids = [frame_id for frame_id in frame_ids if frame_id in track["logit_sums"]]
            if not shared_ids:
                continue
            previous_masks = torch.stack([
                (track["logit_sums"][frame_id] / track["counts"][frame_id]).sigmoid()
                > mask_threshold
                for frame_id in shared_ids
            ])
            local_positions = [frame_id - start for frame_id in shared_ids]
            for local_idx in range(len(local_scores)):
                current_masks = local_masks[local_idx, local_positions]
                intersection = (previous_masks & current_masks).sum().item()
                union = (previous_masks | current_masks).sum().item()
                ious[candidate_row, local_idx] = intersection / union if union else 0.0
                slot_agreement[candidate_row, local_idx] = (
                    int(local_query_indices[local_idx]) == dominant_query_slot
                )

        local_to_track: dict[int, int] = {}
        if ious.size:
            association_score = ious + query_slot_bonus * slot_agreement.astype(np.float32)
            rows, cols = linear_sum_assignment(-association_score)
            for row, col in zip(rows.tolist(), cols.tolist()):
                strong_mask_match = ious[row, col] >= track_match_iou
                slot_supported_match = (
                    slot_agreement[row, col] and ious[row, col] >= query_slot_min_iou
                )
                if strong_mask_match or slot_supported_match:
                    local_to_track[col] = candidate_track_ids[row]

        for local_idx in range(len(local_scores)):
            track_id = local_to_track.get(local_idx)
            if track_id is None:
                track_id = len(tracks)
                tracks.append({
                    "logit_sums": {},
                    "counts": {},
                    "score_sum": 0.0,
                    "score_count": 0,
                    "window_count": 0,
                    "query_slot_counts": {},
                })
            track = tracks[track_id]
            query_slot = int(local_query_indices[local_idx])
            track["query_slot_counts"][query_slot] = (
                track["query_slot_counts"].get(query_slot, 0) + 1
            )
            for local_frame_idx, frame_id in enumerate(frame_ids):
                if frame_id in track["logit_sums"]:
                    track["logit_sums"][frame_id] += local_logits[local_idx, local_frame_idx]
                    track["counts"][frame_id] += 1
                else:
                    track["logit_sums"][frame_id] = local_logits[local_idx, local_frame_idx].clone()
                    track["counts"][frame_id] = 1
            track["score_sum"] += float(local_scores[local_idx])
            track["score_count"] += 1
            track["window_count"] += 1

        if verbose:
            best_score = float(local_scores.max()) if len(local_scores) else float("nan")
            matched_count = len(local_to_track)
            print(
                f"    window {window_idx} (frames {start}-{start + window.shape[0] - 1}): "
                f"kept={len(local_scores)} matched_existing={matched_count} "
                f"new={len(local_scores) - matched_count} best_score={best_score:.4f}"
            )

    required_windows = min(min_track_windows, len(starts))
    tracks = [track for track in tracks if track["window_count"] >= required_windows]
    tracks.sort(
        key=lambda track: track["score_sum"] / max(track["score_count"], 1),
        reverse=True,
    )
    if not tracks:
        assert mask_h is not None and mask_w is not None
        return (
            torch.empty((num_frames, 0, mask_h, mask_w), device=images.device),
            torch.empty((0,), device=images.device),
        )

    full_logits = torch.full(
        (num_frames, len(tracks), mask_h, mask_w),
        -20.0,
        dtype=torch.float32,
        device=images.device,
    )
    scores = torch.empty((len(tracks),), dtype=torch.float32, device=images.device)
    for track_idx, track in enumerate(tracks):
        scores[track_idx] = track["score_sum"] / track["score_count"]
        for frame_id, logit_sum in track["logit_sums"].items():
            full_logits[frame_id, track_idx] = (
                logit_sum / track["counts"][frame_id]
            ).to(images.device)
    return full_logits, scores


def _flow_smooth_track_logits(
    track_logits: torch.Tensor,
    images: torch.Tensor,
    current_frame_weight: float,
) -> torch.Tensor:
    """Temporally smooth logits after warping the prior frame into the current.

    Farneback backward flow (current -> previous) supplies cv2.remap's
    current-pixel-to-source coordinates. Smoothing is applied only when a
    track has predictions in both adjacent frames, so it does not propagate
    masks into frames where the associated track was absent.
    """
    if current_frame_weight >= 1.0 or track_logits.shape[0] < 2 or track_logits.shape[1] == 0:
        return track_logits
    if not 0.0 < current_frame_weight <= 1.0:
        raise ValueError("current_frame_weight must be in (0, 1]")

    device = track_logits.device
    logits = track_logits.detach().float().cpu().numpy()  # (T, K, H, W)
    mask_h, mask_w = logits.shape[-2:]
    grays = []
    for frame_tensor in images:
        frame_rgb = (
            frame_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255
        ).astype(np.uint8)
        grays.append(cv2.resize(
            cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY),
            (mask_w, mask_h),
            interpolation=cv2.INTER_AREA,
        ))
    grid_x, grid_y = np.meshgrid(
        np.arange(mask_w, dtype=np.float32),
        np.arange(mask_h, dtype=np.float32),
    )
    smoothed = logits.copy()
    observed = logits.max(axis=(2, 3)) > -19.0  # -20 is the missing-track sentinel

    for frame_idx in range(1, logits.shape[0]):
        backward_flow = cv2.calcOpticalFlowFarneback(
            grays[frame_idx],
            grays[frame_idx - 1],
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0,
        )
        map_x = grid_x + backward_flow[..., 0]
        map_y = grid_y + backward_flow[..., 1]
        for track_idx in range(logits.shape[1]):
            if not (observed[frame_idx, track_idx] and observed[frame_idx - 1, track_idx]):
                continue
            warped_previous = cv2.remap(
                smoothed[frame_idx - 1, track_idx],
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=-20.0,
            )
            smoothed[frame_idx, track_idx] = (
                current_frame_weight * logits[frame_idx, track_idx]
                + (1.0 - current_frame_weight) * warped_previous
            )

    return torch.from_numpy(smoothed).to(device)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-root-path", default=None,
        help="A YTVIS-style dataset root (test_root/annotations.json + test_root/frames/); "
             "--num-videos random videos are picked from it. Mutually exclusive with "
             "--frames-dir.",
    )
    parser.add_argument(
        "--frames-dir", default=None,
        help="Run inference on a single video's worth of frames directly, bypassing "
             "annotations.json entirely -- every image file in this directory (sorted by "
             "filename) is treated as one video's frames, in order. No ground truth exists in "
             "this mode, so --show-gt is ignored. Mutually exclusive with --test-root-path.",
    )
    parser.add_argument("--vggt-checkpoint-path", required=True)
    parser.add_argument("--query-tracker-checkpoint", required=True)
    parser.add_argument("--output-dir", default="./viz_out")
    parser.add_argument("--num-videos", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0, help="Random seed for video selection.")
    parser.add_argument(
        "--window-size", type=int, default=CONFIG.data.num_frames,
        help="Max frames per forward() call (default: CONFIG.data.num_frames, the length "
             "QueryHead's recurrence was actually trained on). Recurrent state resets for "
             "each window; persistent identities are recovered by overlap matching.",
    )
    parser.add_argument(
        "--window-overlap", type=int, default=2,
        help="Frames shared by consecutive reset windows for mask-IoU track association "
             "(default: 2; must be smaller than --window-size).",
    )
    parser.add_argument(
        "--track-match-iou", type=float, default=0.3,
        help="Minimum mask IoU on shared frames for associating a window-local detection "
             "with an existing full-video track.",
    )
    parser.add_argument(
        "--query-slot-bonus", type=float, default=0.2,
        help="Association-score bonus when a local detection uses the global track's "
             "dominant learned query slot. Helps preserve identity when mask IoU jitters.",
    )
    parser.add_argument(
        "--query-slot-min-iou", type=float, default=0.05,
        help="Minimum overlap IoU for accepting a same-query-slot association even when it "
             "does not reach --track-match-iou.",
    )
    parser.add_argument(
        "--min-track-windows", type=int, default=2,
        help="Discard tracks observed in fewer than this many windows, suppressing "
             "single-window temporal flicker. Automatically reduced for short videos.",
    )
    parser.add_argument(
        "--as-video", action="store_true",
        help="Save a single stitched <output-dir>/video_<video_id>.mp4 per clip instead of "
             "individual per-frame PNGs.",
    )
    parser.add_argument(
        "--verbose-windows", action="store_true",
        help="Print per-window top classifier score / foreground area fraction -- for "
             "diagnosing query-state drift across many chained windows (see "
             "_run_windowed_inference's docstring).",
    )
    parser.add_argument(
        "--fps", type=float, default=2.0,
        help="Playback frame rate for --as-video (2.0 default -- keeps each frame visible "
             "instead of flashing by; motion smoothness is bounded by the source frame count, "
             "not fps, since no frame interpolation is done).",
    )
    parser.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    parser.add_argument("--mask-threshold", type=float, default=CONFIG.eval.mask_threshold)
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Same as debug_eval.py's flag of the same name -- pass a negative value to disable NMS.",
    )
    parser.add_argument(
        "--min-area-pixels", type=int, default=CONFIG.eval.min_area_pixels,
        help="Same as debug_eval.py's flag of the same name -- 0 disables this filter.",
    )
    parser.add_argument(
        "--min-component-pixels", type=int, default=64,
        help="Remove disconnected full-resolution mask components smaller than this many "
             "pixels in each query/frame after bilinear logit upsampling. 0 disables cleanup.",
    )
    parser.add_argument(
        "--temporal-current-weight", type=float, default=0.7,
        help="Current-frame weight for optical-flow-warped temporal logit smoothing "
             "(default: 0.7). 1.0 disables smoothing; lower values are smoother but lag more.",
    )
    parser.add_argument(
        "--show-gt", action="store_true",
        help="Also draw this video's ground-truth track masks as white outlines (see "
             "_draw_gt_outlines) alongside predicted (filled, colored) masks, for direct "
             "visual comparison. Outline, not fill, so GT stays visible even where it "
             "overlaps a predicted mask.",
    )
    parser.add_argument(
        "--image-resolution", type=int, default=CONFIG.data.image_resolution,
        help="Passed to load_and_preprocess_images -- resize target, NOT a clip-length setting.",
    )
    parser.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    parser.add_argument("--device", default=CONFIG.eval.device)
    parser.add_argument(
        "--use-dense-head-for-masks", action="store_true",
        help="Must be set if --query-tracker-checkpoint was trained with train.py's "
             "--use-dense-head-for-masks (see query_head.py's module docstring, DEPTH-FUSED "
             "MASK PREDICTION) -- otherwise QueryTracker is built without depth_fusion, and the "
             "checkpoint's depth_fusion.* weights are silently dropped on load (same failure "
             "mode as omitting the flag in train.py: _load_compatible_model_state tolerates the "
             "resulting unexpected keys instead of erroring, so this fails silently, not loudly, "
             "if forgotten).",
    )
    args = parser.parse_args()
    nms_iou_threshold = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    if (args.test_root_path is None) == (args.frames_dir is None):
        raise ValueError("Exactly one of --test-root-path or --frames-dir must be set.")

    if args.frames_dir is not None:
        if args.show_gt:
            raise ValueError("--show-gt requires --test-root-path (no ground truth in --frames-dir mode).")
        exts = (".jpg", ".jpeg", ".png", ".bmp")
        frame_names = sorted(f for f in os.listdir(args.frames_dir) if f.lower().endswith(exts))
        if not frame_names:
            raise FileNotFoundError(f"No image files found under {args.frames_dir}")
        picked = [{"id": os.path.basename(os.path.normpath(args.frames_dir)), "file_names": frame_names}]
        anns_by_video_id = {}
        frames_root = args.frames_dir
    else:
        with open(os.path.join(args.test_root_path, "annotations.json")) as f:
            gt_data = json.load(f)
        videos = gt_data["videos"]

        anns_by_video_id = {}
        for ann in gt_data["annotations"]:
            anns_by_video_id.setdefault(ann["video_id"], []).append(ann)

        rng = random.Random(args.seed)
        picked = rng.sample(videos, k=min(args.num_videos, len(videos)))
        frames_root = os.path.join(args.test_root_path, "frames")

    device = torch.device(args.device)
    model = QueryTracker(
        checkpoint_path=args.vggt_checkpoint_path, patch_size=CONFIG.model.patch_size,
        use_dense_head_for_masks=args.use_dense_head_for_masks,
    ).to(device)
    state = load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()
    print(f"Loaded checkpoint from step {state.get('step', '?')}")

    os.makedirs(args.output_dir, exist_ok=True)

    for video in picked:
        video_id = video["id"]
        frame_paths = [os.path.join(frames_root, name) for name in video["file_names"]]
        print(f"video_id={video_id}: {len(frame_paths)} real frame(s)")

        images = load_and_preprocess_images(
            frame_paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)  # (T, 3, target_h, target_w)
        target_h, target_w = images.shape[-2], images.shape[-1]
        patch_h, patch_w = target_h // CONFIG.model.patch_size, target_w // CONFIG.model.patch_size

        if not 0 <= args.window_overlap < args.window_size:
            raise ValueError("--window-overlap must satisfy 0 <= overlap < window-size")
        stride = args.window_size - args.window_overlap
        num_windows = (
            1 if images.shape[0] <= args.window_size
            else 1 + -(-(images.shape[0] - args.window_size) // stride)
        )
        if num_windows > 1:
            print(
                f"  running {num_windows} reset window(s) of up to {args.window_size} "
                f"frames with {args.window_overlap}-frame overlap"
            )
        mask_logits, track_scores = _run_windowed_inference(
            model,
            images,
            patch_h,
            patch_w,
            window_size=args.window_size,
            window_overlap=args.window_overlap,
            mask_threshold=args.mask_threshold,
            keep_threshold=args.keep_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_area_pixels=args.min_area_pixels,
            track_match_iou=args.track_match_iou,
            query_slot_bonus=args.query_slot_bonus,
            query_slot_min_iou=args.query_slot_min_iou,
            min_track_windows=args.min_track_windows,
            verbose=args.verbose_windows,
        )
        mask_logits = _flow_smooth_track_logits(
            mask_logits,
            images,
            current_frame_weight=args.temporal_current_weight,
        )
        num_kept = track_scores.numel()
        scores = track_scores.tolist()
        print(f"  {num_kept} kept detection(s), scores={[f'{s:.3f}' for s in scores]}")

        kept_masks_full = _refine_selected_masks(
            mask_logits,
            torch.arange(num_kept, device=mask_logits.device),
            output_size=(target_h, target_w),
            mask_threshold=args.mask_threshold,
            min_component_pixels=args.min_component_pixels,
        )

        if args.show_gt:
            # ann["segmentations"] has one entry per real frame, same order
            # as video["file_names"] -- since this script loads every real
            # frame (no YTVISDataset fixed-window resampling), GT frame
            # index t and prediction frame index t SHOULD line up 1:1;
            # verified below rather than assumed, in case a dataset's
            # annotations.json disagrees with the actual frame file count.
            gt_masks_full = _load_gt_masks(
                video, anns_by_video_id.get(video_id, []), target_h, target_w
            )  # (num_gt_tracks, T_full, target_h, target_w)
            print(f"  {gt_masks_full.shape[0]} GT track(s) (drawn as white outlines)")
            if gt_masks_full.shape[0] > 0 and gt_masks_full.shape[1] != images.shape[0]:
                print(
                    f"  WARNING: GT has {gt_masks_full.shape[1]} frame(s) but {images.shape[0]} "
                    f"real frame(s) were loaded -- annotations.json disagrees with the actual "
                    f"frame count; skipping GT overlay for this video to avoid misaligned frames."
                )
                gt_masks_full = np.zeros((0, 0, target_h, target_w), dtype=bool)
        else:
            gt_masks_full = None

        frame_imgs = []
        for t in range(images.shape[0]):
            frame_masks = kept_masks_full[:, t]  # (num_kept, target_h, target_w)
            frame_img = _overlay_masks(images[t].cpu(), frame_masks, scores)
            if gt_masks_full is not None and gt_masks_full.shape[0] > 0:
                frame_img = _draw_gt_outlines(frame_img, gt_masks_full[:, t])
            frame_imgs.append(frame_img)

        if args.as_video:
            out_path = os.path.join(args.output_dir, f"video_{video_id}.mp4")
            _write_video(frame_imgs, out_path, fps=args.fps)
            print(f"  saved {len(frame_imgs)}-frame video to {out_path}")
        else:
            video_dir = os.path.join(args.output_dir, f"video_{video_id}")
            os.makedirs(video_dir, exist_ok=True)
            for t, frame_img in enumerate(frame_imgs):
                out_path = os.path.join(video_dir, f"frame_{t}.png")
                frame_img.save(out_path)
            print(f"  saved {len(frame_imgs)} frame(s) to {video_dir}/")

    print("\nDone.")


if __name__ == "__main__":
    main()

