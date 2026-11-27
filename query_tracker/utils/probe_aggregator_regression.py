#!/usr/bin/env python3
"""Does the REAL feature path beat the pipeline's scalars at predicting
observed surface fraction? Measured on a few hundred tracks, before paying
for a full cache rebuild.

WHY THIS EXISTS
---------------------------------------------------------------------
diagnose_label_predictability reported a 0.631 multivariate bound for
gt_surface_visibility_fraction over the video-computable columns in the
joined label-study table (peripherality, angular_span_deg, n_track_frames,
back_or_side_visible, geom_margin, clip_angle_span_deg).

That is NOT a ceiling on a video-only head, because this label HAS a
video-side cause: observed surface fraction is fixed by the camera
trajectory and the object's shape, both of which are in the video. A single
scalar like angular_span_deg cannot distinguish a smooth 180-degree orbit
from 180 degrees of jitter-and-return, and encodes nothing about shape. The
head's 64-frame feature sequence through a 3D-aware frozen aggregator has
strictly more information, so 0.631 is a FLOOR for it.

The honest way to settle it is to measure the real features directly. This
script does that on a SUBSET (--limit-videos, default 60) rather than
rebuilding the whole cache:

    extract features exactly as build_track_cache does
      -> match tracks to GT via the RLE mask tracks the labels are joined on
      -> fit a small ridge regression on pooled per-track features
      -> report Spearman / R^2 / AUROC-at-threshold, vs. the 0.631 floor

DECISION RULE
  * clearly above 0.631-equivalent  -> features carry what the scalars miss;
                                       build the full cache.
  * at or below it                  -> the real feature path is no better
                                       than six scalars. The problem is the
                                       features or the aggregator's grip on
                                       this quantity, not the label. Do NOT
                                       rebuild; investigate first.

Metrics are reported on HELD-OUT tracks, split by VIDEO (never by track --
tracks from one video share a trajectory, so a track-level split leaks).

WHAT THIS DOES NOT TELL YOU
  A ridge fit on pooled features is a weaker model than the transformer
  head, so a positive result is a lower bound on the head and a negative
  result is not fully conclusive. It is a cheap directional read, not a
  substitute for training.

Frames are read from EITHER layout, and the nested one writes nothing:
    --frames-root  <dir>                      <dir>/<video>/
    --dataset-root <dir> --frames-subpath P   <dir>/batch_*/P/<video>/

Usage:
    python -m query_tracker.utils.probe_aggregator_regression \
        --joined-jsonl /gscratch/krishna/aagate/synth-bench-work/label_study/train_pipeline_joined_geom.jsonl \
        --dataset-root /gscratch/krishna/aagate/synth-bench-split/train/pipeline_batches \
        --frames-subpath output/step1_frames \
        --vggt-checkpoint-path /path/to/vggt_omega.pt \
        --query-tracker-checkpoint /path/to/phase1.pt \
        --limit-videos 60

MASK-TRACK FORMAT (cost a full probe run to get wrong once)
-----------------------------------------------------------------------
rle_json points at the PIPELINE's own per-video file, not at a built
all_annotations.json. Its shape is

    {video}_rle.json      rle_data[ORIGINAL_frame_idx][obj_idx] -> COCO RLE
    {video}_objects.json  {"total_frames": N, "objects": [name, ...]}

obj_id from the joined table IS obj_idx (0-based positional), per
objects_jsonl.py: "verified against real pipeline output". The outer index
is the ORIGINAL frame index -- the saved JPEGs are a subsample
(frame_skip = total_frames // 300), so saved position p maps to original
index selected_frame_indices(...)[p]. build_annotations.py is the
authoritative reference for all of this; keep this reader in step with it.

Every way of getting the above wrong produces an EMPTY track, not an
error, so gt_boxes_from_rle takes a `debug` dict and names its failure
mode rather than returning a bare None.
"""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch

from query_tracker.config import CONFIG
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from query_tracker.track_class_head import (
    subsample_frame_indices,
    track_features_from_boxes,
    APPEARANCE_DIM,
    depth_conf_features,
    project_appearance,
)
from query_tracker.utils.visualize import _run_windowed_inference
from query_tracker.matcher import box_cxcywh_to_xyxy, generalized_box_iou
from vggt_omega.models.heads import DenseHead
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL, _decode_segmentation
from PIL import Image as PILImage
from query_tracker.ytvis_dataloader import _aspect_ratio_crop_box
from vggt_omega.utils.load_fn import (
    compute_target_shape,
    load_and_preprocess_images,
)

# The floor this probe is measured against: the multivariate logistic bound
# over the video-computable columns of the joined table.
SCALAR_FLOOR_AUROC = 0.631


# ----------------------------------------------------------------- labels

def load_joined(path, target_field, min_box_iou):
    """Group labeled rows by (video, rle_json). Returns {video: [row, ...]}.

    Rows without a target never matched a GT object; rows without an
    rle_json have no mask track to build features from. Both are unusable.
    """
    by_video = defaultdict(list)
    n_read = n_no_target = n_no_rle = n_low_iou = 0
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        n_read += 1
        r = json.loads(line)
        t = r.get(target_field)
        if t is None or t == "":
            n_no_target += 1
            continue
        if not r.get("rle_json"):
            n_no_rle += 1
            continue
        if min_box_iou is not None:
            iou = r.get("geom_box_iou")
            if iou is None or float(iou) < min_box_iou:
                n_low_iou += 1
                continue
        r = dict(r)
        r[target_field] = float(t)
        by_video[r["video"]].append(r)
    stats = dict(read=n_read, no_target=n_no_target, no_rle=n_no_rle,
                 low_iou=n_low_iou,
                 usable=sum(len(v) for v in by_video.values()),
                 videos=len(by_video))
    return by_video, stats


def resolve_frame_dir(video, rows, frames_root, dataset_root, frames_subpath,
                      batch_cache):
    """Find the directory holding one video's frames, in either layout.

    FLAT:   <frames_root>/<video>/
    NESTED: <dataset_root>/batch_*/<frames_subpath>/<video>/

    The nested case is the pipeline's own on-disk layout (e.g.
    .../pipeline_batches/batch_039/output/step1_frames/<video>/), which is
    what build_annotations.py --frames-subpath consumes. Reading it in place
    avoids materializing a flat tree -- 270k symlinks that a near-full
    filesystem will refuse anyway (measured: Errno 122 on a 99%-full gpfs).

    The joined table carries batch_id per row, so the owning batch is looked
    up directly rather than by scanning every batch dir. Batch ids appear
    both bare ("039") and prefixed ("batch_039") in real files, so both
    spellings are tried before falling back to a scan.
    """
    if frames_root is not None:
        d = os.path.join(frames_root, video)
        return d if os.path.isdir(d) else None

    # Nested: try this video's own batch_id first.
    for r in rows:
        bid = r.get("batch_id")
        if bid is None:
            continue
        bid = str(bid)
        for name in (bid, f"batch_{bid}"):
            d = os.path.join(dataset_root, name, frames_subpath, video)
            if os.path.isdir(d):
                return d

    # Fall back to scanning batches (batch_id absent, or names disagree).
    if not batch_cache:
        try:
            batch_cache.extend(sorted(
                e.name for e in os.scandir(dataset_root)
                if e.is_dir() and e.name.startswith("batch_")))
        except OSError:
            batch_cache.append("")      # mark as attempted
    for name in batch_cache:
        if not name:
            continue
        d = os.path.join(dataset_root, name, frames_subpath, video)
        if os.path.isdir(d):
            return d
    return None


def selected_frame_indices(total_frames, num_saved):
    """The ORIGINAL video frame indices that correspond to the saved JPEGs.

    build_annotations.py subsamples with frame_skip = total_frames // 300 and
    keeps every index where i % frame_skip == 0. The mask-track RLE is indexed
    by ORIGINAL frame index, while the probe's track boxes are indexed by
    SAVED frame position, so the two only line up through this mapping.

    Mirrors build_annotations.py's own truncation when the counts disagree
    (seen in practice: a run where saving was interrupted).
    """
    frame_skip = max(1, total_frames // 300)
    idxs = [i for i in range(total_frames) if i % frame_skip == 0]
    if len(idxs) != num_saved:
        n = min(len(idxs), num_saved)
        idxs = idxs[:n]
    return idxs


def gt_boxes_from_rle(rle_path, obj_id, num_frames, height, width,
                      debug=None):
    """Decode one object's mask track to normalized (cx,cy,w,h) per frame.

    FORMAT (authoritative source: build_annotations.py, which is the only
    other reader of these pipeline files):

        {video}_rle.json      -> rle_data[orig_frame_idx][obj_idx] = COCO RLE
        {video}_objects.json  -> {"total_frames": N, "objects": [name, ...]}

    Three things about this are easy to get wrong, and getting any of them
    wrong yields an empty track rather than an error:

      1. It is a LIST indexed [frame][object], NOT a dict keyed by obj_id.
      2. obj_id IS the positional object index -- build_annotations.py keys
         objects.jsonl rows by (batch_id, seq_name, obj_idx) directly.
      3. The outer index is the ORIGINAL frame index. The saved JPEGs are a
         subsample of those, so position i in our frame list is original
         index selected_indices[i]. Indexing the RLE by saved position
         silently reads the wrong frame (and runs off the end on long
         videos).

    RLE is rescaled to (height, width) by _decode_segmentation, which handles
    the annotations-encoded-at-a-different-resolution case.

    Returns (num_frames, 4) float32 with ABSENT_BOX_SENTINEL where the object
    has no mask, or None if the track can't be read. `debug` is an optional
    dict that accumulates a reason count per failure mode.
    """
    def fail(reason):
        if debug is not None:
            debug[reason] = debug.get(reason, 0) + 1
        return None

    if not os.path.exists(rle_path):
        return fail(f"rle file missing")

    obj_path = re.sub(r"_rle\.json$", "_objects.json", rle_path)
    total_frames = None
    if os.path.exists(obj_path):
        try:
            with open(obj_path) as f:
                total_frames = json.load(f).get("total_frames")
        except (OSError, ValueError):
            total_frames = None

    try:
        with open(rle_path) as f:
            rle_data = json.load(f)
    except (OSError, ValueError):
        return fail("rle file unreadable")

    if not isinstance(rle_data, list) or not rle_data:
        return fail(f"rle not a non-empty list (got {type(rle_data).__name__})")

    try:
        oi = int(obj_id)
    except (TypeError, ValueError):
        return fail(f"obj_id not an int ({obj_id!r})")

    # total_frames comes from the sibling objects.json; without it, fall back
    # to the RLE's own length, which IS the original frame count.
    if total_frames is None:
        total_frames = len(rle_data)
    sel = selected_frame_indices(int(total_frames), num_frames)
    if not sel:
        return fail("no selected frame indices")

    n_obj = max(len(fr) for fr in rle_data if isinstance(fr, list)) \
        if any(isinstance(fr, list) for fr in rle_data) else 0
    if oi >= n_obj:
        return fail(f"obj_id {oi} >= {n_obj} objects in rle")

    out = np.full((num_frames, 4), ABSENT_BOX_SENTINEL, dtype=np.float32)
    n_present = 0
    for pos, orig_idx in enumerate(sel):
        if pos >= num_frames or orig_idx >= len(rle_data):
            break
        frame = rle_data[orig_idx]
        if not isinstance(frame, list) or oi >= len(frame):
            continue
        segm = frame[oi]
        if segm is None or segm == []:
            continue
        mask = _decode_segmentation(segm, height, width)
        if not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        x1, x2 = float(xs.min()), float(xs.max() + 1)
        y1, y2 = float(ys.min()), float(ys.max() + 1)
        out[pos] = [((x1 + x2) / 2) / width, ((y1 + y2) / 2) / height,
                    (x2 - x1) / width, (y2 - y1) / height]
        n_present += 1

    if n_present == 0:
        return fail("decoded but empty on every frame")
    return out


@torch.no_grad()
def gather_appearance(model, images, frame_idx, track_boxes, present,
                      patch_h, patch_w, window_size, seed):
    """(t, N, APPEARANCE_DIM) appearance features, zero where absent.

    A VERBATIM port of build_track_cache._gather_appearance. The probe exists
    to measure what the cache would contain, so any divergence here makes its
    number meaningless -- keep the two in step.

    _run_windowed_inference averages BOXES across overlapping windows and
    does not surface per-track query embeddings (an embedding has no
    comparable averaging semantics), so appearance is a second pass: re-run
    the window covering each subsampled frame and read the track's own query
    slot, identified by the query whose predicted box best matches the
    assembled track at that frame.
    """
    num_sub, num_tracks = len(frame_idx), track_boxes.shape[1]
    out = torch.zeros(num_sub, num_tracks, APPEARANCE_DIM, device=track_boxes.device)
    total_frames = images.shape[0]

    for si, f in enumerate(frame_idx.tolist()):
        if not present[si].any():
            continue
        start = max(0, min(f - window_size // 2, total_frames - window_size))
        local_f = f - start
        outputs = model(images[start:start + window_size], patch_h, patch_w,
                        initial_output_queries=None)
        frame_boxes = outputs["box_logits"][0, local_f, :, :4].sigmoid()
        frame_queries = outputs["output_queries_per_frame"][0, local_f]
        proj = project_appearance(frame_queries, seed=seed)

        present_tracks = torch.nonzero(present[si], as_tuple=True)[0]
        tb = track_boxes[f, present_tracks].clamp(0, 1)
        iou = generalized_box_iou(box_cxcywh_to_xyxy(tb),
                                  box_cxcywh_to_xyxy(frame_boxes))
        best = iou.argmax(dim=1)
        out[si, present_tracks] = proj[best]

    return out


# ----------------------------------------------------------- track matching

def match_tracks_to_gt(track_boxes, gt_boxes, sentinel, min_iou):
    """Greedy IoU matching between discovered tracks and GT mask tracks.

    track_boxes: (T, N, 4) normalized cxcywh, sentinel where absent.
    gt_boxes:    (T, G, 4) same convention.
    Returns list of (track_idx, gt_idx, iou), highest IoU first, each index
    used at most once.
    """
    T, N, _ = track_boxes.shape
    G = gt_boxes.shape[1]
    if N == 0 or G == 0:
        return []

    def to_xyxy(b):
        cx, cy, w, h = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)

    tb, gb = to_xyxy(track_boxes), to_xyxy(gt_boxes)
    t_present = (track_boxes != sentinel).any(dim=-1)   # (T, N)
    g_present = (gt_boxes != sentinel).any(dim=-1)      # (T, G)

    iou_sum = torch.zeros((N, G), dtype=torch.float64)
    iou_cnt = torch.zeros((N, G), dtype=torch.float64)
    for t in range(T):
        tp, gp = t_present[t], g_present[t]
        if not tp.any() or not gp.any():
            continue
        a, b = tb[t], gb[t]
        x1 = torch.maximum(a[:, None, 0], b[None, :, 0])
        y1 = torch.maximum(a[:, None, 1], b[None, :, 1])
        x2 = torch.minimum(a[:, None, 2], b[None, :, 2])
        y2 = torch.minimum(a[:, None, 3], b[None, :, 3])
        inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
        area_a = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])).clamp(min=0)
        area_b = ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).clamp(min=0)
        union = area_a[:, None] + area_b[None, :] - inter
        iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
        valid = tp[:, None] & gp[None, :]
        iou_sum += torch.where(valid, iou, torch.zeros_like(iou)).double()
        iou_cnt += valid.double()

    mean_iou = torch.where(iou_cnt > 0, iou_sum / iou_cnt,
                           torch.zeros_like(iou_sum)).numpy()
    pairs = [(i, j, float(mean_iou[i, j]))
             for i in range(N) for j in range(G) if mean_iou[i, j] >= min_iou]
    pairs.sort(key=lambda p: -p[2])
    used_t, used_g, out = set(), set(), []
    for i, j, s in pairs:
        if i in used_t or j in used_g:
            continue
        used_t.add(i)
        used_g.add(j)
        out.append((i, j, s))
    return out


# ------------------------------------------------------------ pooled feats

def pool_track_features(feats, present):
    """feats: (t, N, F) per-frame features; present: (t, N) bool.
    Returns (N, 4F + 1): per-track mean/std/min/max over PRESENT frames,
    plus the present-frame fraction. Absent frames carry a sentinel, so
    including them would make the pooled value a function of track length.
    """
    t, N, F = feats.shape
    m = present.unsqueeze(-1).to(feats.dtype)              # (t, N, 1)
    cnt = m.sum(dim=0).clamp(min=1.0)                      # (N, 1)
    mean = (feats * m).sum(dim=0) / cnt
    var = ((feats - mean.unsqueeze(0)) ** 2 * m).sum(dim=0) / cnt
    std = var.clamp(min=0).sqrt()
    big = torch.finfo(feats.dtype).max
    mn = torch.where(present.unsqueeze(-1), feats, torch.full_like(feats, big)).min(dim=0).values
    mx = torch.where(present.unsqueeze(-1), feats, torch.full_like(feats, -big)).max(dim=0).values
    mn = torch.where(cnt > 0, mn, torch.zeros_like(mn))
    mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
    frac = (cnt / max(t, 1)).to(feats.dtype)
    return torch.cat([mean, std, mn, mx, frac], dim=-1)


# ---------------------------------------------------------------- metrics

def spearman(a, b):
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x), dtype=np.float64)
        r[order] = np.arange(len(x), dtype=np.float64)
        # average ties, so a constant vector doesn't fake a correlation
        xs = x[order]
        i = 0
        while i < len(xs):
            j = i
            while j + 1 < len(xs) and xs[j + 1] == xs[i]:
                j += 1
            if j > i:
                r[order[i:j + 1]] = (i + j) / 2.0
            i = j + 1
        return r
    ra, rb = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(scores, labels):
    """Tie-averaged rank AUROC. A constant score must give exactly 0.5."""
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    """Standardize on TRAIN stats only, then closed-form ridge."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    A = (Xtr - mu) / sd
    B = (Xte - mu) / sd
    A = np.hstack([A, np.ones((len(A), 1))])
    B = np.hstack([B, np.ones((len(B), 1))])
    d = A.shape[1]
    reg = alpha * np.eye(d)
    reg[-1, -1] = 0.0            # never penalize the intercept
    w = np.linalg.solve(A.T @ A + reg, A.T @ ytr)
    return B @ w


# -------------------------------------------------------------------- main

# @torch.no_grad() IS LOAD-BEARING, not a tidiness nicety. build_track_cache.py
# has it on its main(); this file did not, and the depth/appearance passes
# ported from there consequently ran WITH grad enabled -- every chunk built an
# autograd graph that conf_parts then kept alive. Measured: 20 GiB retained
# across 13 chunks, OOM on a 23 GiB card while the per-chunk peak was only
# 1.6 GiB. The windowed box pass has its own inner no_grad(), which is why
# only the two new passes leaked.
@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--joined-jsonl", required=True)
    p.add_argument("--frames-root", default=None,
                   help="FLAT layout: <frames-root>/<video>/. Mutually "
                        "exclusive with --dataset-root.")
    p.add_argument("--dataset-root", default=None,
                   help="NESTED layout: the parent of batch_* dirs. Requires "
                        "--frames-subpath. Reads the pipeline's own tree in "
                        "place, writing nothing.")
    p.add_argument("--frames-subpath", default="output/step1_frames",
                   help="with --dataset-root: <dataset-root>/batch_*/"
                        "<subpath>/<video>/ (default: output/step1_frames)")
    p.add_argument("--rle-root", default=None,
                   help="directory rle_json paths resolve against "
                        "(default: alongside --joined-jsonl)")
    p.add_argument("--target-field", default="gt_surface_visibility_fraction")
    p.add_argument("--min-geom-box-iou", type=float, default=0.0,
                   help="drop rows below this join quality (their label may "
                        "belong to a different object); 0 keeps all. Default "
                        "0 deliberately: at 0.4 this cost 874 of 2863 "
                        "labeled rows (~44%% of the data) to buy ~96%% vs "
                        "~93%% match accuracy, and at this sample size the "
                        "extra data is worth far more than the cleaner join.")
    p.add_argument("--vggt-checkpoint-path", required=True)
    p.add_argument("--query-tracker-checkpoint", required=True)
    p.add_argument("--limit-videos", type=int, default=400,
                   help="More videos is the difference between a readable "
                        "number and noise: at 60 videos (~117 tracks, 40 "
                        "validation) the Spearman null band is +/-0.32, so a "
                        "genuinely useful weak signal reports as zero about "
                        "half the time. ~400 videos puts it near +/-0.11.")
    # Both feature blocks default ON here, unlike build_track_cache.py where
    # they are opt-in: this probe exists to measure the FULL feature path.
    # Geometry alone is the known-insufficient configuration.
    p.add_argument("--with-appearance", dest="with_appearance",
                   action="store_true", default=True,
                   help="narrow fixed random projection of the query "
                        "embedding (default on)")
    p.add_argument("--no-appearance", dest="with_appearance", action="store_false")
    p.add_argument("--with-depth-conf", dest="with_depth_conf",
                   action="store_true", default=True,
                   help="DenseHead confidence stats inside each box (default on)")
    p.add_argument("--no-depth-conf", dest="with_depth_conf", action="store_false")
    p.add_argument("--appearance-seed", type=int, default=0,
                   help="must match the cache's --appearance-seed")
    p.add_argument("--use-gt-boxes", action="store_true",
                   help="Build features from the GT MASK TRACKS instead of "
                        "phase-1-discovered tracks, bypassing inference and "
                        "IoU matching entirely. This REMOVES phase 1 from the "
                        "dependency chain, which otherwise confounds every "
                        "number this probe produces: weak boxes lose 37%% of "
                        "GT objects to matching (plausibly the low-surface- "
                        "fraction end), corrupt the box features directly, "
                        "and fragment one object into several partial tracks "
                        "that each carry the WHOLE object's label. A null "
                        "result WITH phase 1 cannot distinguish 'these "
                        "features do not carry the label' from 'phase 1's "
                        "boxes are too weak to expose it'; this mode can. "
                        "Combine with --no-appearance --no-depth-conf for a "
                        "zero-GPU run.")
    p.add_argument("--shard-file", default=None,
                   help="append each video's pooled features here as they "
                        "are computed (JSONL). Makes the run RESUMABLE: on "
                        "ckpt-all a preemption otherwise discards everything "
                        "(measured: 8h15m of work lost to one requeue, "
                        "because the probe keeps all state in memory).")
    p.add_argument("--resume", action="store_true",
                   help="with --shard-file, skip videos already present in "
                        "it and reuse their features. Safe because the video "
                        "order is derived from --seed and --limit-videos, so "
                        "the same arguments reproduce the same list.")
    p.add_argument("--depth-conf-chunk", type=int, default=CONFIG.data.num_frames,
                   help="frames per aggregator call in the depth-confidence "
                        "pass. Aggregator global attention is O(tokens^2) and "
                        "all 64 frames at once needs ~258 GiB in fp32, so "
                        "this MUST stay small; the default matches the "
                        "window size used everywhere else. Raise only to "
                        "give depth features more temporal context, and "
                        "expect memory to grow quadratically.")
    # EVERY inference default below MUST match build_track_cache.py's. These
    # govern how tracks are ASSEMBLED (window overlap, slot bonus, minimum
    # windows), so a probe run with different values measures different
    # tracks than the cache would contain -- and its number then says
    # nothing about what the cache-trained head would reach. Sourced from
    # CONFIG where the cache builder does, so they cannot drift apart.
    p.add_argument("--max-frames", type=int, default=CONFIG.model.track_class_max_frames)
    p.add_argument("--match-iou", type=float, default=0.3)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="binarization point for the comparable AUROC number")
    p.add_argument("--alpha", type=float, default=10.0, help="ridge strength")
    p.add_argument("--val-frac", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    p.add_argument("--resize-mode", default=CONFIG.data.resize_mode,
                   help="'balanced' or 'max_size'; defaults to the same "
                        "CONFIG value build_track_cache.py uses, so probe "
                        "features match cache features exactly")
    p.add_argument("--window-size", type=int, default=CONFIG.data.num_frames)
    p.add_argument("--window-overlap", type=int, default=2)
    p.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    p.add_argument("--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold)
    p.add_argument("--min-box-area", type=float, default=CONFIG.eval.min_box_area)
    p.add_argument("--track-match-iou", type=float, default=0.3)
    p.add_argument("--query-slot-bonus", type=float, default=0.2)
    p.add_argument("--query-slot-min-iou", type=float, default=0.05)
    p.add_argument("--min-track-windows", type=int, default=2)
    p.add_argument("--save-features", default=None,
                   help="optional .npz dump of (X, y, video) for reuse")
    args = p.parse_args()

    if (args.frames_root is None) == (args.dataset_root is None):
        p.error("give exactly one of --frames-root (flat layout) or "
                "--dataset-root (nested per-batch layout)")
    if args.dataset_root and not args.frames_subpath:
        p.error("--dataset-root requires --frames-subpath")

    min_iou = None if args.min_geom_box_iou is None or args.min_geom_box_iou <= 0 \
        else args.min_geom_box_iou
    by_video, stats = load_joined(args.joined_jsonl, args.target_field, min_iou)
    print(f"joined table: read {stats['read']}, usable {stats['usable']} "
          f"across {stats['videos']} videos")
    print(f"  dropped: no target {stats['no_target']}, no rle_json "
          f"{stats['no_rle']}, geom_box_iou<{min_iou} {stats['low_iou']}")
    if not by_video:
        print("\nERROR: nothing usable -- check --target-field and rle_json.")
        return

    rle_root = args.rle_root or os.path.dirname(os.path.abspath(args.joined_jsonl))
    rng = np.random.default_rng(args.seed)
    videos = sorted(by_video)
    rng.shuffle(videos)
    videos = videos[:args.limit_videos]
    print(f"probing {len(videos)} videos\n")

    device = args.device
    # The model is only needed for inference (discovered tracks) or for a
    # learned feature block. A geometry-only GT run needs neither, so skip
    # loading a 1B checkpoint it would never call -- that is what makes the
    # run take minutes on a CPU node instead of waiting for a GPU.
    needs_model = (not args.use_gt_boxes) or args.with_appearance \
        or args.with_depth_conf
    model = None
    if needs_model:
        model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path,
                             patch_size=CONFIG.model.patch_size).to(device)
        load_query_tracker_checkpoint(model, args.query_tracker_checkpoint,
                                      device=device)
        model.eval()
    else:
        print("no model loaded: GT boxes with no learned feature blocks")

    # DenseHead weights live in the SAME VGGT-Omega checkpoint the aggregator
    # came from; QueryTracker just never builds the module. Same construction
    # as build_track_cache.py.
    dense_head = None
    if args.with_depth_conf:
        from query_tracker.query_tracker import _load_prefixed_weights
        dense_head = DenseHead(dim_in=2 * CONFIG.model.embed_dim,
                               patch_size=CONFIG.model.patch_size).to(device)
        _load_prefixed_weights(dense_head, args.vggt_checkpoint_path, "dense_head.")
        dense_head.eval()
        print("DenseHead loaded for depth-confidence features")

    if args.use_gt_boxes:
        print("\nMODE: GT BOXES -- phase 1 is OUT of the dependency chain.")
        print("  Features come from the GT mask tracks, not discovered ones.")
        print("  No inference, no IoU matching, no fragmentation, and no")
        print("  objects lost to matching. This is an UPPER BOUND relative to")
        print("  the pipeline's own segmentation quality -- not a true")
        print("  ceiling, since the mask tracks are themselves pipeline")
        print("  output (see the geom_box_iou join filter).")
        print("  Read it AGAINST a discovered-track run:")
        print("    GT strong + discovered null -> phase 1 is the bottleneck;")
        print("                                   the label and features are")
        print("                                   fine, proceed on architecture")
        print("    both null                   -> features or label are the")
        print("                                   problem; better boxes will")
        print("                                   not rescue it")

    blocks = ["box-geometry"]
    if args.with_depth_conf:
        blocks.append("depth-conf")
    if args.with_appearance:
        blocks.append(f"appearance(seed={args.appearance_seed})")
    print(f"feature blocks: {' + '.join(blocks)}")
    if not args.with_appearance:
        print("  WARNING: appearance is OFF. Box geometry alone is the "
              "configuration that\n           already saturated at ~0.674 "
              "then degraded (track_class_head.py);\n           a weak "
              "result here says nothing about the full feature path.")

    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    if args.frames_root:
        print(f"frames: FLAT  {args.frames_root}/<video>/")
    else:
        print(f"frames: NESTED {args.dataset_root}/batch_*/"
              f"{args.frames_subpath}/<video>/  (read in place)")

    # Resume state. Each line is one VIDEO's contribution, so a partially
    # written video is simply absent rather than half-counted -- the write
    # happens once, after that video's features are complete.
    X, y, vid_of = [], [], []
    done_videos: set[str] = set()
    n_resumed_tracks = 0
    if args.shard_file and args.resume and os.path.exists(args.shard_file):
        n_bad = 0
        with open(args.shard_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    for row, tgt in zip(rec["X"], rec["y"]):
                        X.append(np.asarray(row, dtype=np.float64))
                        y.append(float(tgt))
                        vid_of.append(rec["video"])
                    done_videos.add(rec["video"])
                except (ValueError, KeyError, TypeError):
                    n_bad += 1          # truncated final line after a kill
        print(f"resume: {len(done_videos)} videos already done "
              f"({len(X)} tracks){f', {n_bad} unreadable line(s) skipped' if n_bad else ''}")
        n_resumed_tracks = len(X)

    shard_out = None
    if args.shard_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.shard_file)) or ".",
                    exist_ok=True)
        shard_out = open(args.shard_file, "a")
    n_matched = n_unmatched = 0
    n_no_frames = 0
    batch_cache: list[str] = []

    for vi, video in enumerate(videos):
        if video in done_videos:
            continue
        rows = by_video[video]
        frame_dir = resolve_frame_dir(
            video, rows, args.frames_root, args.dataset_root,
            args.frames_subpath, batch_cache)
        if frame_dir is None:
            n_no_frames += 1
            print(f"[{vi+1}/{len(videos)}] {video}: frames not found, skipping")
            continue
        names = sorted(n for n in os.listdir(frame_dir)
                       if n.lower().endswith((".jpg", ".jpeg", ".png")))
        if not names:
            print(f"[{vi+1}/{len(videos)}] {video}: no frames, skipping")
            continue
        paths = [os.path.join(frame_dir, n) for n in names]

        # With --use-gt-boxes and both learned feature blocks off, nothing
        # needs pixels on the GPU -- only the frame DIMENSIONS, to decode the
        # RLE into normalised boxes. Skipping the load makes a geometry-only
        # GT run cost no GPU time at all (and no aggregator forwards), which
        # is the point: it answers "is this label learnable from trajectory
        # shape" with phase 1 and the aggregator both out of the path.
        needs_pixels = not (args.use_gt_boxes and not args.with_appearance
                            and not args.with_depth_conf)
        if needs_pixels:
            images = load_and_preprocess_images(
                paths, mode=args.resize_mode,
                image_resolution=args.image_resolution,
                patch_size=CONFIG.model.patch_size,
            ).to(device)
            H, W = images.shape[-2], images.shape[-1]
        else:
            images = None
            # Same preprocessing geometry the real path would produce, read
            # from one frame's header rather than decoding every frame.
            with PILImage.open(paths[0]) as im:
                src_w, src_h = im.size
            crop = _aspect_ratio_crop_box(src_w, src_h)
            H, W = compute_target_shape(
                crop[2] - crop[0], crop[3] - crop[1],
                mode=args.resize_mode,
                image_resolution=args.image_resolution,
                patch_size=CONFIG.model.patch_size,
            )

        if args.use_gt_boxes:
            # No inference, no matching. T is simply the saved frame count,
            # and each GT mask track becomes a "track" directly below.
            T = len(names)
            track_boxes = track_frame_scores = None
        else:
            with torch.no_grad():
                track_boxes, _scores, track_frame_scores = _run_windowed_inference(
                    model, images,
                    H // CONFIG.model.patch_size, W // CONFIG.model.patch_size,
                    window_size=args.window_size, window_overlap=args.window_overlap,
                    keep_threshold=args.keep_threshold,
                    nms_iou_threshold=args.nms_iou_threshold,
                    min_box_area=args.min_box_area, track_class_threshold=None,
                    track_match_iou=args.track_match_iou,
                    query_slot_bonus=args.query_slot_bonus,
                    query_slot_min_iou=args.query_slot_min_iou,
                    min_track_windows=args.min_track_windows,
                )
            T, N = track_boxes.shape[0], track_boxes.shape[1]
            if N == 0:
                print(f"[{vi+1}/{len(videos)}] {video}: no tracks")
                continue

        # GT mask tracks for this video's labeled objects.
        rle_debug: dict[str, int] = {}
        gt_list, gt_rows = [], []
        for r in rows:
            rp = r["rle_json"]
            rp = rp if os.path.isabs(rp) else os.path.join(rle_root, rp)
            g = gt_boxes_from_rle(rp, r.get("obj_id"), T, H, W,
                                  debug=rle_debug)
            if g is None:
                continue
            gt_list.append(g)
            gt_rows.append(r)
        if not gt_list:
            # Name the failure mode. A bare "no readable mask tracks" on
            # every video is indistinguishable between a wrong --rle-root, a
            # format mismatch and genuinely empty masks -- which cost a full
            # probe run to tell apart once already.
            why = ", ".join(f"{k} x{v}" for k, v in sorted(rle_debug.items()))
            print(f"[{vi+1}/{len(videos)}] {video}: no readable mask tracks"
                  f"{' (' + why + ')' if why else ''}")
            first = rows[0]["rle_json"]
            if vi == 0:
                fp = first if os.path.isabs(first) else os.path.join(rle_root, first)
                print(f"      first rle path tried: {fp}")
                print(f"      exists: {os.path.exists(fp)}")
            continue
        gt_stack = np.stack(gt_list, axis=1)            # (T, G, 4)
        if args.use_gt_boxes:
            gt_boxes = torch.from_numpy(gt_stack).to(
                device=device, dtype=torch.float32)
        else:
            gt_boxes = torch.from_numpy(gt_stack).to(track_boxes)

        if args.use_gt_boxes:
            # Identity "matching": GT track j IS track j, so no object is
            # lost to IoU matching and no track carries another object's
            # label. This is precisely the confound being removed.
            track_boxes = gt_boxes
            N = gt_boxes.shape[1]
            # GT boxes have no detector score. A GT box is present by
            # definition, so objectness is 1 where present and the sentinel
            # elsewhere -- keeping the feature LAYOUT identical to the
            # discovered-track path so the two runs' numbers compare.
            present_gt = (gt_boxes != sentinel.to(gt_boxes)).any(dim=-1)
            track_frame_scores = torch.where(
                present_gt, torch.ones_like(gt_boxes[..., 0]),
                torch.zeros_like(gt_boxes[..., 0]))
            matches = [(j, j, 1.0) for j in range(N)]
        else:
            matches = match_tracks_to_gt(
                track_boxes.cpu(), gt_boxes.cpu(), sentinel, args.match_iou)
            if not matches:
                n_unmatched += len(gt_rows)
                print(f"[{vi+1}/{len(videos)}] {video}: 0/{len(gt_rows)} matched")
                continue

        # Features exactly as build_track_cache computes them, INCLUDING the
        # concat ORDER (boxes -> depth_conf -> appearance). Box geometry
        # alone is the configuration that already plateaued at ~0.674 and
        # then degraded (see track_class_head.py) -- measuring only that
        # block and reporting it as the feature path's ceiling is how this
        # probe produced a meaningless 0.544 once already.
        idx = torch.as_tensor(
            subsample_frame_indices(T, args.max_frames),
            dtype=torch.long, device=track_boxes.device)
        boxes_sub = track_boxes[idx]
        present = (boxes_sub != sentinel.to(boxes_sub)).any(dim=-1)
        coords = boxes_sub.clamp(1e-6, 1 - 1e-6)
        coord_logits = torch.log(coords / (1 - coords))
        obj_logits = torch.logit(track_frame_scores[idx].clamp(1e-6, 1 - 1e-6))
        box_logits = torch.cat([coord_logits, obj_logits.unsqueeze(-1)], dim=-1)
        feats = track_features_from_boxes(box_logits, present).cpu()

        # Both learned blocks need pixels. needs_pixels above is the
        # negation of exactly this condition, so images is never None here --
        # asserted rather than assumed, because a future flag change could
        # silently decouple the two and produce a confusing NoneType error
        # deep inside the aggregator.
        if (args.with_appearance or dense_head is not None) and images is None:
            raise RuntimeError(
                "images were not loaded but a learned feature block is "
                "enabled -- needs_pixels and the feature flags disagree")

        if dense_head is not None:
            # CHUNKED, and it must be. build_track_cache.py runs the
            # aggregator on all --max-frames (64) subsampled frames in ONE
            # call; at patch_size 16 / resolution 512 that is 64*1029 =
            # 65856 tokens, and the aggregator's GLOBAL attention is
            # O(tokens^2) -- a 258 GiB attention matrix in fp32 (autocast is
            # explicitly disabled for the DenseHead pass). Measured: OOM
            # trying to allocate 268.65 GiB on a 23.46 GiB rtx6k.
            #
            # No existing script in the repo passes --with-depth-conf, so
            # that allocation had never been exercised; this probe was the
            # first caller to reach it.
            #
            # Depth confidence is PER-FRAME -- frame t's confidence map does
            # not depend on the other 63 -- so chunking changes only how
            # much temporal context the aggregator sees, not the shape or
            # meaning of the output. The chunk size is --window-size (5 by
            # default), which is what the aggregator is run at EVERYWHERE
            # else in this pipeline, including the windowed box pass whose
            # features these are concatenated with. That makes the depth
            # features consistent with the box features rather than
            # computed under a context no other code path uses.
            sub_images = images[idx]
            chunk = max(1, args.depth_conf_chunk)
            conf_parts = []
            for c0 in range(0, sub_images.shape[0], chunk):
                ci = sub_images[c0:c0 + chunk]
                _pt, agg_list, pts = frames_to_patch_tokens(
                    model.aggregator, ci, return_aggregator_outputs=True)
                with torch.autocast(device_type="cuda", enabled=False):
                    _depth, dconf = dense_head(
                        agg_list, images=ci.unsqueeze(0), patch_token_start=pts)
                conf_parts.append(dconf[0])
                del agg_list, _pt, _depth, dconf
            depth_conf_all = torch.cat(conf_parts, dim=0)
            del conf_parts
            dc = depth_conf_features(depth_conf_all, boxes_sub.clamp(0, 1), present)
            del depth_conf_all
            feats = torch.cat([feats, dc.cpu()], dim=-1)

        if args.with_appearance:
            appearance = gather_appearance(
                model, images, idx, track_boxes, present,
                patch_h=H // CONFIG.model.patch_size,
                patch_w=W // CONFIG.model.patch_size,
                window_size=args.window_size, seed=args.appearance_seed)
            feats = torch.cat([feats, appearance.cpu()], dim=-1)

        pooled = pool_track_features(feats, present.cpu()).numpy()

        if vi < 3 and device == "cuda" and torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            print(f"      peak VRAM so far: {peak:.2f} GiB "
                  f"({T} frames, {N} tracks)")

        vx, vy = [], []
        for ti, gj, _s in matches:
            X.append(pooled[ti])
            y.append(gt_rows[gj][args.target_field])
            vid_of.append(video)
            vx.append([float(z) for z in pooled[ti]])
            vy.append(float(gt_rows[gj][args.target_field]))
        if shard_out is not None and vx:
            # One flush per video: cheap relative to a video's inference, and
            # it is what makes the file survive a SIGTERM mid-video.
            shard_out.write(json.dumps({"video": video, "X": vx, "y": vy}) + "\n")
            shard_out.flush()
            os.fsync(shard_out.fileno())
        n_matched += len(matches)
        n_unmatched += len(gt_rows) - len(matches)
        print(f"[{vi+1}/{len(videos)}] {video}: {len(matches)}/{len(gt_rows)} matched")

    if n_no_frames:
        print(f"\n{n_no_frames}/{len(videos)} videos had no frames directory.")
    if n_no_frames == len(videos):
        where = (f"{args.frames_root}/<video>/" if args.frames_root
                 else f"{args.dataset_root}/batch_*/{args.frames_subpath}/<video>/")
        print(f"\nERROR: no video resolved to a frames directory.")
        print(f"  looked for: {where}")
        print(f"  Check the layout with:")
        print(f"    python3 temp/check_frames_exist.py --objects-jsonl "
              f"{args.joined_jsonl} \\")
        print(f"        {'--frames-root <dir> --search' if args.frames_root else f'--dataset-root {args.dataset_root} --frames-subpath {args.frames_subpath}'}")
        return
    if len(X) < 20:
        print(f"\nERROR: only {len(X)} matched tracks -- too few to fit. "
              f"Raise --limit-videos or lower --match-iou.")
        return

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vid_of = np.asarray(vid_of)
    n_matched += n_resumed_tracks
    if shard_out is not None:
        shard_out.close()
    if n_resumed_tracks:
        print(f"\n(of which {n_resumed_tracks} tracks came from "
              f"{len(done_videos)} resumed videos; the unmatched count below "
              f"covers only videos processed in THIS run)")
    if args.use_gt_boxes:
        print(f"\nGT tracks: {n_matched} (none lost to matching -- "
              f"identity assignment), feature dim {X.shape[1]}")
    else:
        print(f"\nmatched {n_matched} tracks "
              f"({n_unmatched} GT objects unmatched), "
              f"feature dim {X.shape[1]}")
    print(f"target: min {y.min():.3f} max {y.max():.3f} mean {y.mean():.3f} "
          f"std {y.std():.3f}")
    print(f"  at threshold {args.threshold}: "
          f"{100.0 * (y >= args.threshold).mean():.1f}% positive")

    # WITHIN- vs BETWEEN-VIDEO VARIANCE. The split is by video, so only
    # within-video target variation is learnable from a track's own
    # features; if surface fraction is near-constant per trajectory, the
    # best any track-level model can do is predict the video's mean, and a
    # weak result says nothing about the features. This is one of the two
    # checks the old negative verdict told you to run by hand.
    multi = [v for v in set(vid_of.tolist())
             if int((vid_of == v).sum()) > 1]
    if multi:
        within, between = [], []
        gmean = float(y.mean())
        for v in multi:
            yy = y[vid_of == v]
            within.append(float(yy.var()))
            between.append((float(yy.mean()) - gmean) ** 2)
        w, b = float(np.mean(within)), float(np.mean(between))
        frac = w / (w + b) if (w + b) > 0 else float("nan")
        print(f"\ntarget variance decomposition ({len(multi)} videos with "
              f">1 track):")
        print(f"  mean within-video var   {w:.5f}")
        print(f"  mean between-video var  {b:.5f}")
        print(f"  within / total          {frac:.3f}")
        if frac < 0.25:
            print("  -> Target is largely a property of the VIDEO, not the")
            print("     track. A video-split model has little to learn from")
            print("     per-track features; consider predicting per-video")
            print("     instead, or expect a low ceiling here regardless of")
            print("     feature quality.")
    else:
        print("\n(only one track per video -- cannot decompose target "
              "variance)")

    if args.save_features:
        np.savez(args.save_features, X=X, y=y, video=vid_of)
        print(f"  saved features -> {args.save_features}")

    # Split by VIDEO: tracks from one video share a trajectory, so a
    # track-level split would leak the thing being predicted.
    uniq = np.array(sorted(set(vid_of.tolist())))
    rng2 = np.random.default_rng(args.seed + 1)
    rng2.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * args.val_frac)))
    val_v = set(uniq[:n_val].tolist())
    is_val = np.array([v in val_v for v in vid_of])
    if is_val.all() or (~is_val).all():
        print("\nERROR: split degenerate -- too few videos.")
        return

    Xtr, ytr = X[~is_val], y[~is_val]
    Xte, yte = X[is_val], y[is_val]
    print(f"\nsplit by video: train {len(ytr)} tracks / "
          f"{len(uniq) - n_val} videos, val {len(yte)} tracks / {n_val} videos")

    pred = ridge_fit_predict(Xtr, ytr, Xte, args.alpha)

    ss_res = float(((yte - pred) ** 2).sum())
    ss_tot = float(((yte - ytr.mean()) ** 2).sum())   # baseline = train mean
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rho = spearman(pred, yte)
    yb = (yte >= args.threshold).astype(int)
    au = auroc(pred, yb)

    print("\n" + "=" * 68)
    print("HELD-OUT RESULTS (ridge on pooled features, split by video)")
    print("=" * 68)

    # EMPIRICAL NULL BAND. Without this the point estimate is unreadable:
    # at 40 validation tracks the Spearman null is +/-0.32, so "rho = 0.002"
    # and "no signal" and "a real but weak signal" are the same output. The
    # band is measured the same way the statistic is -- same split, same
    # feature matrix, same ridge, labels shuffled WITHIN the training set
    # only, so the permutation respects the video-level split.
    n_perm = 200
    rng_p = np.random.default_rng(args.seed + 7)
    null_rho = []
    for _ in range(n_perm):
        ysh = rng_p.permutation(ytr)
        try:
            pr = ridge_fit_predict(Xtr, ysh, Xte, args.alpha)
            r = spearman(pr, yte)
            if not np.isnan(r):
                null_rho.append(r)
        except np.linalg.LinAlgError:
            continue
    if null_rho:
        null_rho = np.array(null_rho)
        lo, hi = np.percentile(null_rho, [2.5, 97.5])
        sig = np.percentile(null_rho, 95)
    else:
        lo = hi = sig = float("nan")

    print(f"  Spearman rho           {rho:+.3f}")
    print(f"  R^2 (vs train mean)    {r2:+.3f}")
    print(f"  AUROC @ {args.threshold:<14} {au:.3f}")
    print(f"\n  null band (label-permuted, 95%)   "
          f"[{lo:+.3f}, {hi:+.3f}]")
    print(f"  rho needed for significance       {sig:+.3f}  "
          f"(n_val = {len(yte)} tracks / {n_val} videos)")

    # A negative held-out R^2 is NOT evidence of anti-signal at this size:
    # simulation at n_train=77/33 features shows a real population R^2 of
    # 0.11 yields a held-out R^2 near -0.31. Only flag R^2 when the sample
    # is large enough for it to mean something.
    underpowered = not np.isnan(sig) and sig > 0.15

    resolved = (not np.isnan(sig)) and rho > sig
    print()
    if resolved:
        print(f"  -> SIGNAL DETECTED: rho {rho:+.3f} clears the "
              f"{sig:+.3f} null threshold.")
    elif underpowered:
        print(f"  -> INCONCLUSIVE, NOT NEGATIVE. The null band is "
              f"+/-{max(abs(lo), abs(hi)):.2f}, so this run")
        print(f"     cannot distinguish 'no signal' from a usefully weak")
        print(f"     one. Raise --limit-videos (the band shrinks roughly as")
        print(f"     1/sqrt(n_val)) before drawing any conclusion. Do not")
        print(f"     read the negative R^2 as anti-signal -- at this size a")
        print(f"     real signal produces one too.")
    else:
        print(f"  -> No signal, and the run HAD the resolution to see one")
        print(f"     (null threshold {sig:+.3f}). This is a real negative.")

    print(f"\n  scalar floor (6 joined-table columns)   {SCALAR_FLOOR_AUROC:.3f}")
    if not np.isnan(au):
        d = au - SCALAR_FLOOR_AUROC
        print(f"  difference                             {d:+.3f}")
        if underpowered:
            print("  (the floor comparison needs a few hundred validation")
            print("   tracks to be meaningful -- ignore it at this size)")
        elif d >= 0.05:
            print()
            print("  -> Features carry what the scalars miss. Rebuilding the")
            print("     full cache is justified. The transformer head should")
            print("     do better still than this ridge fit.")
        elif d >= 0.0:
            print()
            print("  -> Roughly level with six scalars. Weak, but the ridge")
            print("     fit understates the head.")
        else:
            print()
            print("  -> Below the scalar floor with adequate resolution.")
            print("     Check the diagnostics above before rebuilding.")
    print("=" * 68)
    print("\nNOTE: a ridge fit on pooled features is weaker than the")
    print("transformer head, so treat a positive number as a LOWER bound on")
    print("the head and a negative one as directional, not final.")


if __name__ == "__main__":
    main()

