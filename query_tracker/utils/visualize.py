"""
Standalone visualization script: picks random videos from a YTVIS-style
test_root, runs WINDOWED inference over ALL of each video's real frames (no
fixed clip length is imposed by the dataloader, but see "WINDOWED INFERENCE"
below for why a single unbounded forward pass is still avoided), and saves
the result with kept detections' BOXES overlaid (see query_head.py's module
docstring, "BOX REGRESSION, NOT MASK PREDICTION" -- this model predicts
boxes, not pixel-wise masks) -- either as a directory of per-frame PNGs or
a single stitched MP4.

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
on box IoU over the --window-overlap shared frames. This keeps every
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
     across shared frames. Overlapping boxes are averaged and tracks seen
     in too few windows can be discarded as temporal flicker.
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
from query_tracker.matcher import box_cxcywh_to_xyxy, generalized_box_iou
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.track_class_head import subsample_frame_indices, track_features_from_boxes
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from vggt_omega.utils.load_fn import load_and_preprocess_images

_COLORS = [
    (255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0),
    (175, 82, 222), (255, 214, 10), (90, 200, 250), (255, 45, 85),
]
_GT_COLOR = (255, 255, 255)  # white outline, visually distinct from any predicted-box color


def _load_gt_boxes(video: dict, annotations: list[dict]) -> np.ndarray:
    """video: one entry from annotations.json's "videos" list. annotations:
    every annotation dict for this video_id (unfiltered order/count -- each
    is one GT track). Returns (num_gt_tracks, T_full, 4) float, [0,1]-
    normalized (cx, cy, w, h) -- derived directly from each frame's
    segmentation via the same tight-bbox-from-mask primitive
    ytvis_dataloader.py's _mask_to_bbox uses, at the video's own native
    (height, width) (no crop/resize needed -- boxes are resolution-
    independent once normalized, unlike masks). T_full is every real frame
    in the video (annotations.json's per-annotation "segmentations" list,
    one entry per frame, null where the track is absent) -- NOT resampled/
    padded the way YTVISDataset would for a fixed training clip length.
    ABSENT_BOX_SENTINEL marks frames where a track has no segmentation.
    """
    from query_tracker.ytvis_dataloader import _decode_segmentation, _mask_to_bbox

    raw_h, raw_w = video["height"], video["width"]

    tracks = []
    for ann in annotations:
        frame_boxes = np.stack(
            [_mask_to_bbox(_decode_segmentation(seg, raw_h, raw_w)) for seg in ann["segmentations"]],
            axis=0,
        )  # (T_full, 4)
        tracks.append(frame_boxes)

    if not tracks:
        return np.zeros((0, 0, 4), dtype=np.float32)
    return np.stack(tracks, axis=0).astype(np.float32)  # (num_gt_tracks, T_full, 4)


def _draw_gt_outlines(image: Image.Image, gt_boxes: np.ndarray) -> Image.Image:
    """image: RGB PIL Image. gt_boxes: (num_gt_tracks, 4) float, [0,1]-
    normalized (cx, cy, w, h), ABSENT_BOX_SENTINEL for an absent track in
    this frame. Draws each GT track's box as a white outline -- a rectangle,
    not a filled region, so GT stays visually distinguishable even where it
    overlaps a predicted box's fill (see _overlay_boxes)."""
    width, height = image.size
    draw = ImageDraw.Draw(image)
    sentinel = np.array(ABSENT_BOX_SENTINEL, dtype=np.float32)
    for box in gt_boxes:
        if np.array_equal(box, sentinel):
            continue
        cx, cy, w, h = box
        x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
        x2, y2 = (cx + w / 2) * width, (cy + h / 2) * height
        draw.rectangle([x1, y1, x2, y2], outline=_GT_COLOR, width=2)
    return image


def _overlay_boxes(frame_chw: torch.Tensor, boxes: np.ndarray, scores: list[float]) -> Image.Image:
    """frame_chw: (3, H, W) float in [0, 1]. boxes: (num_kept, 4) float,
    [0,1]-normalized (x1, y1, x2, y2) (already sigmoid'd/converted by the
    caller -- see postprocess_query_predictions). Returns an RGB PIL Image
    with each box drawn as a colored rectangle and its score labeled at the
    top-left corner."""
    frame_uint8 = (frame_chw.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    image = Image.fromarray(frame_uint8, mode="RGB")
    width, height = image.size
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            continue
        color = _COLORS[i % len(_COLORS)]
        px1, py1, px2, py2 = x1 * width, y1 * height, x2 * width, y2 * height
        draw.rectangle([px1, py1, px2, py2], outline=color, width=3)

        label = f"{scores[i]:.2f}"
        label_pos = (px1, max(py1 - 12, 0))
        draw.rectangle(
            [label_pos, (label_pos[0] + 7 * len(label), label_pos[1] + 11)], fill=color
        )
        draw.text(label_pos, label, fill=(255, 255, 255, 255), font=font)

    return image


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
    keep_threshold: float,
    nms_iou_threshold: float | None,
    min_box_area: float,
    track_class_threshold: float | None,
    track_match_iou: float,
    query_slot_bonus: float,
    query_slot_min_iou: float,
    min_track_windows: int,
    verbose: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run reset, overlapping windows and associate detections by overlap IoU.

    Query recurrence is reset for every window, so it never extends beyond
    the clip length used during training. Consecutive windows share
    `window_overlap` frames; Hungarian matching on those shared boxes maps
    each window-local query to a persistent full-video track. Overlapping
    box coordinates are averaged. Tracks seen in fewer than
    `min_track_windows` windows are discarded as transient flicker.

    Returns:
        track_boxes: (T, num_tracks, 4) in [0,1]-normalized (cx, cy, w, h),
            with ABSENT_BOX_SENTINEL where a track was not observed.
        track_scores: (num_tracks,) float in [0,1] -- RECONSTRUCTABILITY,
            one verdict per whole track from TrackClassHead (see
            _score_tracks). This is the "should this object be exported /
            reconstructed" decision, and is NOT an average of anything
            per-frame: the head reads the track's entire box trajectory
            bidirectionally and emits a single judgment, matching how the
            annotation pipeline actually labels (see track_class_head.py's
            module docstring).
        track_frame_scores: (T, num_tracks) float, PER-FRAME OCCUPANCY
            score (that track's own query slot's objectness_logit.sigmoid()
            at that specific frame, averaged across overlapping windows the
            same way box coordinates are) -- 0.0 where the track is absent
            (matches track_boxes' ABSENT_BOX_SENTINEL frames; a caller
            filtering by frame-level confidence should gate on `track_boxes`
            presence first, since a genuinely-absent frame's score here is
            not "low confidence," it's "never predicted").

            NOTE these two answer DIFFERENT questions and are not
            comparable: track_scores asks "is this worth reconstructing?"
            (whole track, one answer), track_frame_scores asks "is the
            object visible here?" (per frame). A track can be confidently
            occupied on every frame and still score low on
            reconstructability, which is exactly the distinction the old
            per-frame classifier could not express.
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

    tracks: list[dict] = []

    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    for window_idx, start in enumerate(starts):
        window = images[start : start + window_size]
        # Deliberately reset recurrent state at every window.
        outputs = model(window, patch_h, patch_w, initial_output_queries=None)
        window_box_logits = outputs["box_logits"][0]  # (T_window, Q, 5)

        local = postprocess_query_predictions(
            window_box_logits,
            keep_threshold=keep_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_box_area=min_box_area,
        )
        local_scores = local["scores"].detach().cpu()
        local_boxes = local["boxes"].detach().cpu()  # (K, T_window, 4) in x1y1x2y2, [0,1]
        local_query_indices = local["query_indices"].detach().cpu()
        frame_ids = list(range(start, start + window.shape[0]))

        # Per-frame OCCUPANCY score for each kept query, read from the raw
        # (un-time-averaged) objectness_logit before objectness_scores
        # collapses time -- see this function's docstring,
        # track_frame_scores. Indexed by local_query_indices
        # (postprocess_query_predictions' own query slot, not the local
        # detection index) since that is what maps back into the Q axis.
        local_frame_scores = (
            window_box_logits[:, local_query_indices, 4].sigmoid().detach().cpu()
        )  # (T_window, K)

        # Tracks with predictions on at least one shared frame are eligible
        # for one-to-one matching against this window's local detections.
        candidate_track_ids = [
            track_id
            for track_id, track in enumerate(tracks)
            if any(frame_id in track["box_sums"] for frame_id in frame_ids)
        ]
        ious = np.zeros((len(candidate_track_ids), len(local_scores)), dtype=np.float32)
        slot_agreement = np.zeros_like(ious, dtype=bool)
        for candidate_row, track_id in enumerate(candidate_track_ids):
            track = tracks[track_id]
            dominant_query_slot = max(
                track["query_slot_counts"], key=track["query_slot_counts"].get
            )
            shared_ids = [frame_id for frame_id in frame_ids if frame_id in track["box_sums"]]
            if not shared_ids:
                continue
            previous_boxes_cxcywh = torch.stack([
                track["box_sums"][frame_id] / track["counts"][frame_id] for frame_id in shared_ids
            ])  # (S, 4) cxcywh
            previous_boxes_xyxy = box_cxcywh_to_xyxy(previous_boxes_cxcywh)
            local_positions = [frame_id - start for frame_id in shared_ids]
            for local_idx in range(len(local_scores)):
                current_boxes_xyxy = local_boxes[local_idx, local_positions]  # (S, 4) xyxy
                per_frame_iou = generalized_box_iou(
                    previous_boxes_xyxy, current_boxes_xyxy
                ).diagonal().clamp(min=0)
                ious[candidate_row, local_idx] = per_frame_iou.mean().item()
                slot_agreement[candidate_row, local_idx] = (
                    int(local_query_indices[local_idx]) == dominant_query_slot
                )

        local_to_track: dict[int, int] = {}
        if ious.size:
            association_score = ious + query_slot_bonus * slot_agreement.astype(np.float32)
            rows, cols = linear_sum_assignment(-association_score)
            for row, col in zip(rows.tolist(), cols.tolist()):
                strong_match = ious[row, col] >= track_match_iou
                slot_supported_match = (
                    slot_agreement[row, col] and ious[row, col] >= query_slot_min_iou
                )
                if strong_match or slot_supported_match:
                    local_to_track[col] = candidate_track_ids[row]

        for local_idx in range(len(local_scores)):
            # Convert this detection's box back to cxcywh for storage/
            # averaging (postprocess_query_predictions returns xyxy).
            x1, y1, x2, y2 = local_boxes[local_idx].unbind(dim=-1)  # each (T_window,)
            box_cxcywh = torch.stack(
                [(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)], dim=-1
            )  # (T_window, 4)

            track_id = local_to_track.get(local_idx)
            if track_id is None:
                track_id = len(tracks)
                tracks.append({
                    "box_sums": {},
                    "counts": {},
                    "frame_score_sums": {},
                    "frame_score_counts": {},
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
                if frame_id in track["box_sums"]:
                    track["box_sums"][frame_id] += box_cxcywh[local_frame_idx]
                    track["counts"][frame_id] += 1
                    track["frame_score_sums"][frame_id] += local_frame_scores[local_frame_idx, local_idx]
                    track["frame_score_counts"][frame_id] += 1
                else:
                    track["box_sums"][frame_id] = box_cxcywh[local_frame_idx].clone()
                    track["counts"][frame_id] = 1
                    track["frame_score_sums"][frame_id] = local_frame_scores[local_frame_idx, local_idx].clone()
                    track["frame_score_counts"][frame_id] = 1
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
        return (
            torch.empty((num_frames, 0, 4), device=images.device),
            torch.empty((0,), device=images.device),
            torch.empty((num_frames, 0), device=images.device),
        )

    full_boxes = sentinel.to(images.device).repeat(num_frames, len(tracks), 1).clone()
    objectness = torch.empty((len(tracks),), dtype=torch.float32, device=images.device)
    full_frame_scores = torch.zeros((num_frames, len(tracks)), dtype=torch.float32, device=images.device)
    for track_idx, track in enumerate(tracks):
        objectness[track_idx] = track["score_sum"] / track["score_count"]
        for frame_id, box_sum in track["box_sums"].items():
            full_boxes[frame_id, track_idx] = (box_sum / track["counts"][frame_id]).to(images.device)
            full_frame_scores[frame_id, track_idx] = (
                track["frame_score_sums"][frame_id] / track["frame_score_counts"][frame_id]
            ).to(images.device)

    scores = _score_tracks(model, full_boxes, full_frame_scores, sentinel)

    # Reconstructability filtering is SEPARATE from the per-window objectness
    # filtering above, and is deliberately opt-in (None = keep everything and
    # report the score without acting on it).
    #
    # These two thresholds gate DIFFERENT quantities on DIFFERENT scales and
    # must not share a value: keep_threshold gates objectness ("is something
    # here?", a well-calibrated per-frame signal trained by loss_objectness),
    # while this gates TrackClassHead's whole-track verdict ("is it worth
    # reconstructing?"). An UNDERTRAINED TrackClassHead emits near-constant
    # probabilities clustered around 0.5, so applying an objectness-appropriate
    # threshold (e.g. 0.85) to it silently removes every detection -- which is
    # a property of the head's training state, not of the detections. Leave
    # this None until the head is actually trained (see train.py's PHASE 2 and
    # the [diag] track_class rolling separation metric).
    if track_class_threshold is not None:
        keep = scores > track_class_threshold
        full_boxes = full_boxes[:, keep]
        scores = scores[keep]
        full_frame_scores = full_frame_scores[:, keep]

    return full_boxes, scores, full_frame_scores


@torch.no_grad()
def _score_tracks(
    model: QueryTracker,
    full_boxes: torch.Tensor,
    full_frame_scores: torch.Tensor,
    sentinel: torch.Tensor,
) -> torch.Tensor:
    """Run TrackClassHead over fully-assembled tracks -> (num_tracks,)
    reconstructability probabilities in [0,1].

    This is the step that structurally could not happen inside the window
    loop above: reconstructability is a property of a WHOLE track, and a
    track only exists after every window has been matched and merged (see
    this module's "WINDOWED INFERENCE" and track_class_head.py's module
    docstring for why a per-frame verdict was the wrong formulation).

    Tracks longer than the head's trained position-embedding span are
    SUBSAMPLED (evenly spread across the whole track, not truncated to a
    prefix) -- see subsample_frame_indices for why strided coverage rather
    than a contiguous chunk.
    """
    num_frames, num_tracks = full_frame_scores.shape
    if num_tracks == 0:
        return torch.empty((0,), device=full_boxes.device)

    head = model.track_class_head
    frame_idx = subsample_frame_indices(num_frames, head.max_frames)
    idx = torch.as_tensor(frame_idx, dtype=torch.long, device=full_boxes.device)

    boxes = full_boxes[idx]  # (t, num_tracks, 4) cxcywh, sentinel where absent
    present = (boxes != sentinel.to(boxes)).any(dim=-1)  # (t, num_tracks)

    # track_features_from_boxes wants RAW box_logits (it applies sigmoid
    # itself, matching how box_head's unbounded output is consumed during
    # training). full_boxes here is already sigmoid'd/averaged [0,1]
    # coordinates, so invert that to keep the feature distribution
    # identical to what the head saw at training time.
    coords = boxes.clamp(1e-6, 1 - 1e-6)
    coord_logits = torch.log(coords / (1 - coords))
    objectness_logits = torch.logit(full_frame_scores[idx].clamp(1e-6, 1 - 1e-6))
    box_logits = torch.cat([coord_logits, objectness_logits.unsqueeze(-1)], dim=-1)

    features = track_features_from_boxes(box_logits, present)

    # If the head was trained on an appearance-augmented cache its input
    # projection is wider than TRACK_FEATURE_DIM, and feeding geometry-only
    # features would be a shape error. Appearance is NOT reconstructable
    # here -- _run_windowed_inference averages boxes across overlapping
    # windows and keeps no query embeddings -- so this fails loudly rather
    # than silently zero-padding, which would feed the head a constant
    # where it expects appearance and quietly degrade its output.
    expected = head.input_proj.in_features
    if features.shape[-1] != expected:
        raise RuntimeError(
            f"TrackClassHead expects {expected} features/frame but windowed inference "
            f"produces {features.shape[-1]}. This checkpoint's head was trained on an "
            f"cache built with EXTRA features (--with-appearance and/or "
            f"--with-depth-conf, see track_class_head.py). This inference path cannot "
            f"reproduce them: it keeps no per-frame query embeddings and never runs "
            f"DenseHead. Score such tracks through build_track_cache.py with the SAME "
            f"flags plus train_track_class.py, or retrain the head on a geometry-only "
            f"cache to use this path."
        )
    return head(features).sigmoid()


def _smooth_track_boxes(track_boxes: torch.Tensor, current_frame_weight: float) -> torch.Tensor:
    """Temporally smooth box coordinates via simple exponential smoothing
    across adjacent frames -- box-regression replacement for the mask-era
    design's optical-flow-warped logit smoothing (_flow_smooth_track_logits),
    which had no clean box equivalent (there's no per-pixel logit field to
    warp for a 4-number box). A box's identity/motion is fully captured by
    its own coordinates, so a much simpler temporal filter suffices: each
    frame's SMOOTHED box is a weighted blend of its own raw prediction and
    the PREVIOUS frame's already-smoothed box (not the previous frame's raw
    box), same recursive-filter structure as the mask-era version.

    Smoothing is applied only when a track has a real (non-sentinel)
    prediction in both the current and previous frame, so it does not
    propagate boxes into frames where the associated track was absent.
    """
    if current_frame_weight >= 1.0 or track_boxes.shape[0] < 2 or track_boxes.shape[1] == 0:
        return track_boxes
    if not 0.0 < current_frame_weight <= 1.0:
        raise ValueError("current_frame_weight must be in (0, 1]")

    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=track_boxes.dtype, device=track_boxes.device)
    observed = (track_boxes != sentinel).any(dim=-1)  # (T, K)
    smoothed = track_boxes.clone()

    for frame_idx in range(1, track_boxes.shape[0]):
        both_observed = observed[frame_idx] & observed[frame_idx - 1]  # (K,)
        if not both_observed.any():
            continue
        blended = (
            current_frame_weight * track_boxes[frame_idx]
            + (1.0 - current_frame_weight) * smoothed[frame_idx - 1]
        )
        smoothed[frame_idx] = torch.where(both_observed.unsqueeze(-1), blended, smoothed[frame_idx])

    return smoothed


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
        help="Frames shared by consecutive reset windows for box-IoU track association "
             "(default: 2; must be smaller than --window-size).",
    )
    parser.add_argument(
        "--track-match-iou", type=float, default=0.3,
        help="Minimum box IoU on shared frames for associating a window-local detection "
             "with an existing full-video track.",
    )
    parser.add_argument(
        "--query-slot-bonus", type=float, default=0.2,
        help="Association-score bonus when a local detection uses the global track's "
             "dominant learned query slot. Helps preserve identity when box IoU jitters.",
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
        help="Print per-window top classifier score / kept-count -- for diagnosing query-state "
             "drift across many chained windows (see _run_windowed_inference's docstring).",
    )
    parser.add_argument(
        "--fps", type=float, default=2.0,
        help="Playback frame rate for --as-video (2.0 default -- keeps each frame visible "
             "instead of flashing by; motion smoothness is bounded by the source frame count, "
             "not fps, since no frame interpolation is done).",
    )
    parser.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold,
        help="Threshold on per-window OBJECTNESS (\"is something here?\") -- what selects "
             "candidate detections inside each window. This is the knob that behaves the way "
             "--keep-threshold did before the two-phase redesign.")
    parser.add_argument("--track-class-threshold", type=float, default=None,
        help="Threshold on per-track RECONSTRUCTABILITY (TrackClassHead's whole-track verdict). "
             "Default None = do not filter, just report the score. Only useful once "
             "TrackClassHead is actually trained -- an undertrained head emits near-constant "
             "probabilities around 0.5, so any aggressive value here removes everything.")
    parser.add_argument(
        "--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold,
        help="Same as eval.py's flag of the same name -- pass a negative value to disable NMS.",
    )
    parser.add_argument(
        "--min-box-area", type=float, default=CONFIG.eval.min_box_area,
        help="Same as eval.py's flag of the same name -- 0 disables this filter.",
    )
    parser.add_argument(
        "--temporal-current-weight", type=float, default=0.7,
        help="Current-frame weight for exponentially-smoothed box-coordinate temporal "
             "smoothing (default: 0.7). 1.0 disables smoothing; lower values are smoother but "
             "lag more.",
    )
    parser.add_argument(
        "--show-gt", action="store_true",
        help="Also draw this video's ground-truth track boxes as white outlines (see "
             "_draw_gt_outlines) alongside predicted (filled-outline, colored) boxes, for direct "
             "visual comparison.",
    )
    parser.add_argument(
        "--image-resolution", type=int, default=CONFIG.data.image_resolution,
        help="Passed to load_and_preprocess_images -- resize target, NOT a clip-length setting.",
    )
    parser.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    parser.add_argument("--device", default=CONFIG.eval.device)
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
        patch_h = images.shape[-2] // CONFIG.model.patch_size
        patch_w = images.shape[-1] // CONFIG.model.patch_size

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
        # track_frame_scores (per-frame classifier confidence) isn't used by
        # this script's own box-overlay output -- only by export_mvsam3d.py,
        # which filters individual frames by confidence rather than just
        # drawing every kept track's every present frame.
        track_boxes, track_scores, _track_frame_scores = _run_windowed_inference(
            model,
            images,
            patch_h,
            patch_w,
            window_size=args.window_size,
            window_overlap=args.window_overlap,
            keep_threshold=args.keep_threshold,
            track_class_threshold=args.track_class_threshold,
            nms_iou_threshold=nms_iou_threshold,
            min_box_area=args.min_box_area,
            track_match_iou=args.track_match_iou,
            query_slot_bonus=args.query_slot_bonus,
            query_slot_min_iou=args.query_slot_min_iou,
            min_track_windows=args.min_track_windows,
            verbose=args.verbose_windows,
        )
        track_boxes = _smooth_track_boxes(track_boxes, current_frame_weight=args.temporal_current_weight)
        num_kept = track_scores.numel()
        scores = track_scores.tolist()
        print(f"  {num_kept} kept detection(s), scores={[f'{s:.3f}' for s in scores]}")

        # Convert to xyxy (what _overlay_boxes/_draw_gt_outlines expect --
        # matches postprocess_query_predictions' own output convention) for
        # drawing, keeping ABSENT_BOX_SENTINEL frames as a degenerate
        # (x2<=x1) box that _overlay_boxes skips drawing.
        sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=track_boxes.dtype, device=track_boxes.device)
        is_sentinel = (track_boxes == sentinel).all(dim=-1)  # (T, num_kept)
        track_boxes_xyxy = box_cxcywh_to_xyxy(track_boxes.clamp(min=0.0, max=1.0))
        track_boxes_xyxy[is_sentinel] = 0.0
        track_boxes_xyxy = track_boxes_xyxy.cpu().numpy()

        if args.show_gt:
            # ann["segmentations"] has one entry per real frame, same order
            # as video["file_names"] -- since this script loads every real
            # frame (no YTVISDataset fixed-window resampling), GT frame
            # index t and prediction frame index t SHOULD line up 1:1;
            # verified below rather than assumed, in case a dataset's
            # annotations.json disagrees with the actual frame file count.
            gt_boxes_full = _load_gt_boxes(video, anns_by_video_id.get(video_id, []))  # (num_gt_tracks, T_full, 4)
            print(f"  {gt_boxes_full.shape[0]} GT track(s) (drawn as white outlines)")
            if gt_boxes_full.shape[0] > 0 and gt_boxes_full.shape[1] != images.shape[0]:
                print(
                    f"  WARNING: GT has {gt_boxes_full.shape[1]} frame(s) but {images.shape[0]} "
                    f"real frame(s) were loaded -- annotations.json disagrees with the actual "
                    f"frame count; skipping GT overlay for this video to avoid misaligned frames."
                )
                gt_boxes_full = np.zeros((0, 0, 4), dtype=np.float32)
        else:
            gt_boxes_full = None

        frame_imgs = []
        for t in range(images.shape[0]):
            frame_boxes = track_boxes_xyxy[t]  # (num_kept, 4)
            frame_img = _overlay_boxes(images[t].cpu(), frame_boxes, scores)
            if gt_boxes_full is not None and gt_boxes_full.shape[0] > 0:
                frame_img = _draw_gt_outlines(frame_img, gt_boxes_full[:, t])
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

