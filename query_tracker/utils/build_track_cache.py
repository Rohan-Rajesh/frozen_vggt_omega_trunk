"""
Build a cached TRACK dataset for phase-2 (TrackClassHead) training.

WHY THIS EXISTS
-----------------------------------------------------------------------
Phase 2 predicts RECONSTRUCTABILITY, which the annotation pipeline decides
over a WHOLE VIDEO (did the camera orbit enough, was the back ever seen --
see utils/objects_jsonl.py's judge_accepted/judge_rejected). But training
previously ran on CONFIG.data.num_frames-length clips (5 frames), so the
head was asked to predict a whole-video property from a 5-frame window that
largely does not determine it: two clips from the same video, one where the
object is well-covered and one where it is not, carry the SAME label. A
large fraction of training examples were therefore effectively mislabeled
from the head's point of view, putting a ceiling on achievable loss no
matter how good the architecture was. That is consistent with what was
observed: separation near zero, loss stuck near the 0.693 chance line, and
near-constant output probabilities.

The box branch does NOT have this problem -- "where is the box" and "is
something here" are genuine per-frame questions that 5 frames answers
fine, and QueryHead's recurrence was only ever trained at that length (see
utils/visualize.py's "WINDOWED INFERENCE"). So phase 1 stays unchanged and
only phase 2's data path moves to long spans.

WHAT THIS PRODUCES
-----------------------------------------------------------------------
One .pt per video containing, for every assembled track:
  - features:  (T_sub, TRACK_FEATURE_DIM) strided across the WHOLE video
  - label:     1 = accepted (CATEGORY_RECONSTRUCTABLE), 0 = rejected
  - gt_iou:    best IoU against the matched GT track (provenance/debugging)
plus per-video metadata. Training then reads these tensors directly with no
aggregator in the loop, which makes a phase-2 run take minutes instead of
hours and makes feature-set ablations cheap.

TRACKS COME FROM REAL INFERENCE ASSEMBLY, NOT FROM GT
-----------------------------------------------------------------------
Tracks are built by the same windowed assembly deployment uses
(_run_windowed_inference), NOT by matching queries to GT boxes the way
criterion.py does during training. This is deliberate: at deployment the
head scores exactly these assembled tracks, including their fragmentation,
missed frames and association errors. Training on clean GT-matched tracks
would train it on a distribution it never sees. It also removes a real
train/inference mismatch -- _score_tracks currently has to invert sigmoids
to rebuild logits, whereas cached features are captured in the inference
path's own units.

The cost is that an assembled track has no inherent label, so one is
assigned by spatio-temporal IoU against GT tracks (see label_tracks):
  - best IoU >= --match-iou        -> that GT track's accepted/rejected label
  - best IoU <  --match-iou        -> dropped by default (no GT correspondence
                                      means no trustworthy label), or kept as
                                      a negative with --unmatched-as-negative.
The second option is a real modeling choice rather than a detail: the
pipeline's annotations are NOT exhaustive, so an unmatched track is often a
REAL object nobody labeled, and calling it "rejected" teaches the head that
real objects are unreconstructable. Default is to drop.

Usage:
    python -m query_tracker.utils.build_track_cache \
        --root-path /path/to/train_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/phase1b.pt \
        --output-dir ./track_cache/train
"""

import argparse
import json
import os

import numpy as np
import torch

from query_tracker.config import CONFIG
from query_tracker.matcher import box_cxcywh_to_xyxy, generalized_box_iou
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from vggt_omega.models.heads import DenseHead
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens
from query_tracker.track_class_head import (
    APPEARANCE_DIM,
    DEPTH_CONF_DIM,
    TRACK_FEATURE_DIM,
    depth_conf_features,
    project_appearance,
    subsample_frame_indices,
    track_features_from_boxes,
)
from query_tracker.utils.objects_jsonl import CATEGORY_RECONSTRUCTABLE
from query_tracker.utils.visualize import _load_gt_boxes, _run_windowed_inference
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from vggt_omega.utils.load_fn import load_and_preprocess_images


def track_gt_iou_matrix(
    track_boxes: torch.Tensor, gt_boxes: torch.Tensor, sentinel: torch.Tensor,
) -> np.ndarray:
    """track_boxes: (T, N, 4) cxcywh predicted (ABSENT_BOX_SENTINEL where the
    track was not observed). gt_boxes: (G, T, 4) cxcywh GT. Returns (N, G)
    spatio-temporal IoU: per-frame box IoU averaged over frames where BOTH
    are present, zero if they never co-occur.

    Averaging over co-present frames only (rather than all T) keeps a short
    track from being penalised for the frames it legitimately does not span
    -- a correctly-localised 20-frame track inside a 300-frame video should
    match its GT object, not score ~0.06 because it is absent elsewhere.
    """
    num_frames, num_tracks = track_boxes.shape[:2]
    num_gt = gt_boxes.shape[0]
    if num_tracks == 0 or num_gt == 0:
        return np.zeros((num_tracks, num_gt), dtype=np.float32)

    pred_present = (track_boxes != sentinel.to(track_boxes)).any(dim=-1)       # (T, N)
    gt_t = gt_boxes.transpose(0, 1).to(track_boxes)                            # (T, G, 4)
    gt_present = (gt_t != sentinel.to(gt_t)).any(dim=-1)                       # (T, G)

    iou_sum = torch.zeros(num_tracks, num_gt, device=track_boxes.device)
    co_count = torch.zeros(num_tracks, num_gt, device=track_boxes.device)
    for t in range(num_frames):
        both = pred_present[t].unsqueeze(1) & gt_present[t].unsqueeze(0)       # (N, G)
        if not both.any():
            continue
        iou = generalized_box_iou(
            box_cxcywh_to_xyxy(track_boxes[t].clamp(0, 1)),
            box_cxcywh_to_xyxy(gt_t[t].clamp(0, 1)),
        ).clamp(min=0)
        iou_sum += torch.where(both, iou, torch.zeros_like(iou))
        co_count += both.float()

    return (iou_sum / co_count.clamp(min=1)).cpu().numpy()


def label_tracks(iou_matrix: np.ndarray, gt_labels: np.ndarray, match_iou: float):
    """Greedy one-to-one assignment of assembled tracks to GT tracks by
    descending IoU. Returns (labels, best_ious, matched_gt) with -1 for an
    unmatched track.

    Greedy rather than Hungarian: an assembled track may legitimately have
    no GT counterpart at all (annotations are not exhaustive), and Hungarian
    would force a global assignment that pairs such a track with whatever GT
    is left over.
    """
    num_tracks, num_gt = iou_matrix.shape
    labels = np.full(num_tracks, -1, dtype=np.int64)
    best = np.zeros(num_tracks, dtype=np.float32)
    matched_gt = np.full(num_tracks, -1, dtype=np.int64)
    if num_tracks == 0 or num_gt == 0:
        return labels, best, matched_gt

    order = np.dstack(np.unravel_index(np.argsort(-iou_matrix, axis=None), iou_matrix.shape))[0]
    used_tracks, used_gt = set(), set()
    for ti, gi in order:
        if iou_matrix[ti, gi] < match_iou:
            break
        if ti in used_tracks or gi in used_gt:
            continue
        labels[ti] = int(gt_labels[gi])
        best[ti] = float(iou_matrix[ti, gi])
        matched_gt[ti] = int(gi)
        used_tracks.add(ti); used_gt.add(gi)

    for ti in range(num_tracks):
        if ti not in used_tracks and num_gt:
            best[ti] = float(iou_matrix[ti].max())
    return labels, best, matched_gt


@torch.no_grad()
def _gather_appearance(
    model, images, frame_idx, track_boxes, present, patch_h, patch_w, window_size, seed,
):
    """Returns (t, N, APPEARANCE_DIM) appearance features for the subsampled
    frames, zeroed where a track is absent.

    For each selected frame, runs the single window containing it, then for
    every track present there picks the query slot whose predicted box best
    matches that track's assembled box, and projects that slot's embedding.
    Matching by box rather than carrying slot identity through assembly
    keeps this entirely out of _run_windowed_inference, which three other
    tools depend on.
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
        frame_boxes = outputs["box_logits"][0, local_f, :, :4].sigmoid()      # (Q, 4)
        frame_queries = outputs["output_queries_per_frame"][0, local_f]       # (Q, D)
        proj = project_appearance(frame_queries, seed=seed)                   # (Q, A)

        present_tracks = torch.nonzero(present[si], as_tuple=True)[0]
        tb = track_boxes[f, present_tracks].clamp(0, 1)                       # (P, 4)
        iou = generalized_box_iou(box_cxcywh_to_xyxy(tb),
                                  box_cxcywh_to_xyxy(frame_boxes))            # (P, Q)
        best = iou.argmax(dim=1)
        out[si, present_tracks] = proj[best]

        # Release this window's model output BEFORE the next forward pass
        # allocates. `outputs` holds the aggregator's returned tensors
        # alive; rebinding it on the next iteration frees it only AFTER
        # that pass has allocated, so two windows' worth coexist at the
        # peak. This loop runs once per subsampled frame (up to
        # --max-frames), so the saving repeats. Under no_grad the amounts
        # are modest -- this is headroom, not the OOM fix.
        del outputs, frame_boxes, frame_queries, proj, iou, tb, best

    return out


def resolve_video_dir(video_name, dataset_root, frames_subpath, batch_cache,
                      video_to_batch):
    """Directory holding one video's frames in the NESTED batch layout.

    <dataset_root>/batch_*/<frames_subpath>/<video_name>/

    annotations.json records NO batch_id per video -- build_annotations.py
    writes only id/file_names/height/width/length/poses, and `id` is a
    running counter, not a batch reference (see build_annotations.py:204).
    So unlike the probe (whose joined table carries batch_id per row) there
    is nothing to look up, and the owning batch has to be found by name.

    The batch list is scanned ONCE and every video name in it memoized, so
    the cost is one directory listing per batch for the whole build rather
    than a scan per video. With ~40 batches and hundreds of videos per
    shard, the per-video version of this is thousands of redundant stat
    calls against a near-full gpfs.
    """
    if video_name in video_to_batch:
        return video_to_batch[video_name]

    if not batch_cache:
        try:
            batch_cache.extend(sorted(
                e.path for e in os.scandir(dataset_root)
                if e.is_dir() and e.name.startswith("batch_")))
        except OSError:
            batch_cache.append("")      # mark as attempted, do not rescan
        # Memoize EVERY video in EVERY batch in one pass.
        for bpath in batch_cache:
            if not bpath:
                continue
            vroot = os.path.join(bpath, frames_subpath)
            try:
                for e in os.scandir(vroot):
                    if e.is_dir():
                        # First batch wins. Video names are unique across
                        # batches in practice; if they collide, a later
                        # batch's frames would silently shadow an earlier
                        # one's, so keep the first and stay deterministic.
                        video_to_batch.setdefault(e.name, e.path)
            except OSError:
                continue

    return video_to_batch.get(video_name)


@torch.no_grad()
def load_targets_jsonl(path: str, field: str) -> dict[tuple[str, str, int], float]:
    """Return {(batch_id, video_name, obj_idx): target} from the pipeline's
    joined table, for every row whose `field` is present and non-null.

    WHY A SEPARATE FILE. The continuous target
    (gt_surface_visibility_fraction) lives ONLY in the joined table, never
    in objects.jsonl, so annotations.json cannot carry it -- it carries
    JOIN KEYS instead (obj_idx/video_name/batch_id, written by
    build_annotations.py). This resolves those keys at cache-build time so
    the target travels with the features.

    batch_id is normalized to the bare form ("039", not "batch_039") on
    BOTH sides, matching objects_jsonl._normalize_batch_id: the two
    pipelines that feed this repo disagree about the prefix, and an
    un-normalized join misses every single row while erroring nowhere.
    """
    out: dict[tuple[str, str, int], float] = {}
    n_rows = n_null = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_rows += 1
            val = row.get(field)
            if val is None:
                n_null += 1
                continue
            bid = row.get("batch_id")
            if isinstance(bid, str) and bid.startswith("batch_"):
                bid = bid[len("batch_"):]
            key = (bid, row.get("video"), row.get("obj_id"))
            try:
                out[key] = float(val)
            except (TypeError, ValueError):
                n_null += 1
    print(f"targets: {len(out)} usable / {n_rows} rows in {os.path.basename(path)} "
          f"({n_null} missing '{field}')")
    if not out:
        raise SystemExit(
            f"ERROR: no usable '{field}' values in {path}. Either the field "
            f"name is wrong or this is not the joined table.")
    return out


def annotation_targets(video_anns: list, targets: dict) -> np.ndarray:
    """Per-annotation target array aligned 1:1 with video_anns (NaN where
    the annotation carries no join key, or the key resolves to no target).

    NaN rather than a sentinel like -1, because -1 is a legal-looking
    regression value that would train the head toward it silently; NaN
    propagates and is caught explicitly by the keep rule below.
    """
    out = np.full(len(video_anns), np.nan, dtype=np.float32)
    for i, ann in enumerate(video_anns):
        if "obj_idx" not in ann or "video_name" not in ann:
            # Annotations built before join keys were added. Loud rather
            # than silently all-NaN: the whole cache would be unusable for
            # regression and nothing else would say why.
            continue
        bid = ann.get("batch_id")
        if isinstance(bid, str) and bid.startswith("batch_"):
            bid = bid[len("batch_"):]
        val = targets.get((bid, ann["video_name"], ann["obj_idx"]))
        if val is not None:
            out[i] = val
    return out


# THE WHOLE BUILD IS INFERENCE. Without this, every aggregator call in the
# depth-confidence pass builds an autograd graph and RETAINS each of the 24
# blocks' activations: at --depth-conf-chunk 5 (5205 tokens, 16 heads, fp32)
# that is ~1.8 GiB per block, ~47 GiB in total, which OOMs part-way through
# the stack at ~20 GiB resident. Under no_grad the same pass is ~2 GiB
# transient. The two helpers above carry their own @torch.no_grad(), which
# is exactly why this one being absent was easy to miss -- the model calls
# made directly in main() (the depth-conf chunk loop) were the only ones
# running with grad enabled.
#
# Measured: torch.OutOfMemoryError allocating 1.64 GiB with 21.92 of 23.46
# GiB already in use, raised inside scaled_dot_product_attention in the
# aggregator's inter-frame block.
@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root-path", required=True,
                   help="Dataset root. By default holds BOTH annotations.json and frames/. "
                        "Override either independently with --annotations-json and "
                        "--frames-root / --dataset-root.")
    p.add_argument("--annotations-json", default=None,
                   help="Path to annotations.json, when it does NOT live under --root-path. "
                        "build_annotations.py writes it wherever --output says, which is "
                        "frequently not the frame tree.")
    p.add_argument("--frames-root", default=None,
                   help="FLAT frame layout: <frames-root>/<video>/frame_*.jpg. Mutually "
                        "exclusive with --dataset-root.")
    p.add_argument("--dataset-root", default=None,
                   help="NESTED (pipeline) frame layout: the parent of the batch_* dirs. "
                        "Each video is found at <dataset-root>/batch_*/<frames-subpath>/"
                        "<video>/. Use this when you have the batches rather than a single "
                        "flat frames dir -- it reads them IN PLACE, with no symlink tree.")
    p.add_argument("--frames-subpath", default="output/step1_frames",
                   help="With --dataset-root: the path from a batch dir down to the dir "
                        "holding per-video frame folders. Must match whatever "
                        "build_annotations.py was given, or the frames found here will not "
                        "be the frames the annotations describe.")
    p.add_argument("--vggt-checkpoint-path", required=True)
    p.add_argument("--query-tracker-checkpoint", required=True,
                   help="Phase-1b checkpoint: supplies the FROZEN box branch.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-frames", type=int, default=CONFIG.model.track_class_max_frames,
                   help="Strided subsample length per track (must match "
                        "CONFIG.model.track_class_max_frames at training time).")
    p.add_argument("--match-iou", type=float, default=0.3,
                   help="Minimum spatio-temporal IoU to label an assembled track from a GT track.")
    p.add_argument("--unmatched-as-negative", action="store_true",
                   help="Keep unmatched tracks as label=0 instead of dropping them. OFF by "
                        "default because the pipeline's annotations are not exhaustive, so an "
                        "unmatched track is often a REAL object nobody labelled.")
    p.add_argument("--targets-jsonl", default=None,
                   help="Joined table (train_pipeline_joined_geom.jsonl) holding "
                        "the CONTINUOUS regression target. When given, each cached "
                        "track gets a 'targets' entry resolved through the "
                        "annotation's (batch_id, video_name, obj_idx) join keys. "
                        "Without it the cache is binary-only, as before.")
    p.add_argument("--target-field", default="gt_surface_visibility_fraction",
                   help="Column of --targets-jsonl to use as the regression target.")
    p.add_argument("--require-target", action="store_true",
                   help="Keep ONLY tracks that resolved a continuous target, dropping "
                        "binary-labelled tracks that did not. Use for a pure regression "
                        "cache. OFF by default so one cache serves both heads: without "
                        "it, a track with a label but no target is still cached, with "
                        "target=NaN for the trainer to mask out.")
    p.add_argument("--limit-videos", type=int, default=None)
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip any video whose output .pt already exists. This is what makes "
                        "the build resumable and safe to run as a preempted SLURM array: a "
                        "requeued task simply re-scans and picks up whatever is still missing.")
    p.add_argument("--shard-index", type=int, default=0,
                   help="This worker's index within --num-shards. Videos are striped across "
                        "shards (i %% num_shards == shard_index) rather than split into "
                        "contiguous blocks, so per-video cost variation (video length) "
                        "averages out across workers instead of concentrating in one.")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--with-appearance", action="store_true",
                   help="Append an APPEARANCE_DIM-wide random projection of the query "
                        "embedding to each frame's features (see track_class_head.py's "
                        "\"APPEARANCE\"). Geometry alone plateaued at ~0.674 val AUROC; this "
                        "adds the only signal the model has about WHAT an object is. Caches "
                        "built with and without this flag are NOT interchangeable -- the "
                        "feature dim differs, and train_track_class.py sizes the head from it.")
    p.add_argument("--appearance-seed", type=int, default=0,
                   help="Seed for the fixed random projection. Must match at inference.")
    p.add_argument("--with-depth-conf", action="store_true",
                   help="Append DEPTH_CONF_DIM per-frame statistics of VGGT-Omega's depth "
                        "confidence inside each track's box (see track_class_head.py's "
                        "\"DEPTH CONFIDENCE\"). This is the only genuinely PER-OBJECT signal "
                        "available beyond geometry -- it targets glass/thin-structure/blur, "
                        "which produce ordinary boxes but unreliable geometry. Requires "
                        "running DenseHead, so the build is substantially slower.")
    # Inference knobs -- must match what deployment uses, or the cached
    # tracks are not the tracks the head will be asked to score.
    p.add_argument("--window-size", type=int, default=CONFIG.data.num_frames)
    p.add_argument("--depth-conf-chunk", type=int, default=CONFIG.data.num_frames,
                   help="frames per aggregator call in the depth-confidence "
                        "pass. Global attention is O(tokens^2): all 64 "
                        "frames at once needs ~258 GiB in fp32. Keep small.")
    p.add_argument("--window-overlap", type=int, default=2)
    p.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    p.add_argument("--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold)
    p.add_argument("--min-box-area", type=float, default=CONFIG.eval.min_box_area)
    p.add_argument("--track-match-iou", type=float, default=0.3)
    p.add_argument("--query-slot-bonus", type=float, default=0.2)
    p.add_argument("--query-slot-min-iou", type=float, default=0.05)
    p.add_argument("--min-track-windows", type=int, default=2)
    p.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    p.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    p.add_argument("--device", default=CONFIG.eval.device)
    args = p.parse_args()
    nms = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    # annotations.json and the frames are frequently in DIFFERENT places:
    # build_annotations.py writes the json wherever --output points, while
    # the frames stay in the pipeline's batch_* tree. Default to the old
    # single-root behaviour, but let either side be overridden.
    if args.frames_root is not None and args.dataset_root is not None:
        p.error("--frames-root and --dataset-root are mutually exclusive: "
                "the frames are either one flat dir or a batch_* tree.")

    ann_path = args.annotations_json or os.path.join(args.root_path, "annotations.json")
    if not os.path.isfile(ann_path):
        p.error(f"no annotations.json at {ann_path} -- pass --annotations-json "
                f"if it does not live under --root-path.")
    with open(ann_path) as f:
        data = json.load(f)
    anns_by_video = {}
    for ann in data["annotations"]:
        anns_by_video.setdefault(ann["video_id"], []).append(ann)
    videos = data["videos"]

    # Loaded ONCE for the whole shard: the joined table is ~9k rows and
    # re-reading it per video would dominate the I/O on a 99%-full gpfs.
    targets_by_key = None
    if args.targets_jsonl:
        if not os.path.isfile(args.targets_jsonl):
            p.error(f"--targets-jsonl does not exist: {args.targets_jsonl}")
        targets_by_key = load_targets_jsonl(args.targets_jsonl, args.target_field)
        n_keyed = sum(1 for a in data["annotations"] if "obj_idx" in a)
        if n_keyed == 0:
            p.error(
                "no annotation carries obj_idx/video_name -- this annotations.json "
                "predates the join keys, so no target can be resolved. Rebuild it "
                "with the current build_annotations.py (add --trust-rle to recover "
                "rejected-stage objects).")
        print(f"join keys: {n_keyed}/{len(data['annotations'])} annotation(s)")
    elif args.require_target:
        p.error("--require-target needs --targets-jsonl.")

    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if args.num_shards > 1:
        videos = [v for i, v in enumerate(videos) if i % args.num_shards == args.shard_index]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(videos)} video(s) assigned")

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path,
                         patch_size=CONFIG.model.patch_size).to(device)
    load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()

    dense_head = None
    if args.with_depth_conf:
        # dense_head.* weights live in the SAME VGGT-Omega checkpoint the
        # aggregator came from; QueryTracker just never builds the module.
        from query_tracker.query_tracker import _load_prefixed_weights
        dense_head = DenseHead(dim_in=2 * CONFIG.model.embed_dim,
                               patch_size=CONFIG.model.patch_size).to(device)
        _load_prefixed_weights(dense_head, args.vggt_checkpoint_path, "dense_head.")
        dense_head.eval()
        print("DenseHead loaded for depth-confidence features")

    os.makedirs(args.output_dir, exist_ok=True)
    # Three layouts, resolved per video below:
    #   FLAT (default)  <root_path>/frames/<file_name>
    #   FLAT (explicit) <frames_root>/<file_name>
    #   NESTED          <dataset_root>/batch_*/<frames_subpath>/<file_name>
    # file_names entries are "<video>/frame_*.jpg" (build_annotations.py:206),
    # i.e. VIDEO-relative, so every layout only has to resolve the dir that
    # holds the video folder and then join the name unchanged.
    nested = args.dataset_root is not None
    frames_root = args.frames_root or os.path.join(args.root_path, "frames")
    if nested:
        if not os.path.isdir(args.dataset_root):
            p.error(f"--dataset-root does not exist: {args.dataset_root}")
        print(f"frames: NESTED {args.dataset_root}/batch_*/{args.frames_subpath}/<video>/")
    else:
        if not os.path.isdir(frames_root):
            p.error(f"frames dir does not exist: {frames_root} -- pass "
                    f"--frames-root for a flat tree, or --dataset-root for "
                    f"a batch_* tree.")
        print(f"frames: FLAT  {frames_root}/<video>/")
    batch_cache: list[str] = []
    video_to_batch: dict[str, str] = {}
    n_unresolved = 0
    n_none_labelled = 0
    n_no_gt = 0
    n_low_iou = 0
    sentinel = torch.tensor(ABSENT_BOX_SENTINEL, dtype=torch.float32)

    # Bound before the loop so each iteration can drop the previous video's
    # frames without a name check.
    images = None
    tot_tracks = tot_kept = tot_pos = tot_neg = tot_unmatched = 0
    tot_targets = 0
    target_vals: list[float] = []
    n_skipped = 0
    for vi, v in enumerate(videos):
        out_path = os.path.join(args.output_dir, f"video_{v['id']}.pt")
        if args.skip_existing and os.path.exists(out_path):
            n_skipped += 1
            continue

        if nested:
            # file_names[i] is "<video>/frame_*.jpg", so the video name is
            # its first component -- taken from the annotations rather than
            # guessed, so it matches what build_annotations.py recorded.
            video_name = v["file_names"][0].split("/")[0]
            vdir = resolve_video_dir(video_name, args.dataset_root,
                                     args.frames_subpath, batch_cache,
                                     video_to_batch)
            if vdir is None:
                # Skip rather than die: one video missing from the batch
                # tree should not take down a 4h shard that has already
                # cached dozens. --skip-existing means a later wave retries
                # it for free if the frames reappear.
                n_unresolved += 1
                print(f"[{vi+1}/{len(videos)}] video_{v['id']} ({video_name}): "
                      f"NOT FOUND under any batch_*/{args.frames_subpath}/ -- skipping")
                continue
            # vdir already ends in the video name; file_names repeats it.
            parent = os.path.dirname(vdir)
            paths = [os.path.join(parent, n) for n in v["file_names"]]
        else:
            paths = [os.path.join(frames_root, n) for n in v["file_names"]]
        # Release the PREVIOUS video's frames before allocating this one's.
        # Without this, `images` is rebound only after the new tensor is
        # allocated, so two whole videos are resident at the peak -- 3.5 GiB
        # for two 600-frame videos, 11.7 GiB for two 2000-frame ones, at
        # 512x512 fp32 on top of weights. Headroom, not the OOM fix: that
        # was the missing @torch.no_grad() on main() (see its comment).
        images = None
        images = load_and_preprocess_images(
            paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)

        track_boxes, _scores, track_frame_scores = _run_windowed_inference(
            model, images,
            images.shape[-2] // CONFIG.model.patch_size,
            images.shape[-1] // CONFIG.model.patch_size,
            window_size=args.window_size, window_overlap=args.window_overlap,
            keep_threshold=args.keep_threshold, nms_iou_threshold=nms,
            min_box_area=args.min_box_area, track_class_threshold=None,
            track_match_iou=args.track_match_iou, query_slot_bonus=args.query_slot_bonus,
            query_slot_min_iou=args.query_slot_min_iou,
            min_track_windows=args.min_track_windows,
        )
        num_tracks = track_boxes.shape[1]
        tot_tracks += num_tracks
        if num_tracks == 0:
            print(f"[{vi+1}/{len(videos)}] video_{v['id']}: no tracks")
            continue

        # _load_gt_boxes iterates this list in order and appends one GT
        # track per annotation, so matched_gt's indices address video_anns
        # one-to-one. Bound to a name here so that correspondence is
        # visible at the point the provenance lookup relies on it.
        video_anns = anns_by_video.get(v["id"], [])
        gt_np = _load_gt_boxes(v, video_anns)
        gt_labels = np.array([
            1 if ann.get("category_id", CATEGORY_RECONSTRUCTABLE) == CATEGORY_RECONSTRUCTABLE else 0
            for ann in anns_by_video.get(v["id"], [])
        ], dtype=np.int64)

        if gt_np.shape[0] and gt_np.shape[1] == track_boxes.shape[0]:
            gt_boxes = torch.from_numpy(gt_np).to(device)
            iou_m = track_gt_iou_matrix(track_boxes, gt_boxes, sentinel)
        else:
            # No GT, or annotations.json disagrees with the real frame count
            # (seen in practice -- see visualize.py's --show-gt warning).
            iou_m = np.zeros((num_tracks, 0), dtype=np.float32)
            gt_labels = np.zeros((0,), dtype=np.int64)

        labels, best_ious, matched_gt = label_tracks(iou_m, gt_labels, args.match_iou)

        # CONTINUOUS TARGET, carried per track through matched_gt.
        #
        # Keyed on TARGET AVAILABILITY, not category_id: a CATEGORY_REJECTED
        # object with a real gt_surface_visibility_fraction is perfectly good
        # regression data -- it is simply an object the pipeline declined to
        # reconstruct, which says nothing about whether its surface coverage
        # was measured. Filtering on category_id here would silently discard
        # ~1226 of the rows --trust-rle was added to recover.
        if targets_by_key is not None:
            ann_targets = annotation_targets(video_anns, targets_by_key)
            track_targets = np.array(
                [ann_targets[int(matched_gt[i])] if 0 <= int(matched_gt[i]) < len(ann_targets)
                 else np.nan
                 for i in range(num_tracks)], dtype=np.float32)
        else:
            track_targets = np.full(num_tracks, np.nan, dtype=np.float32)

        # Strided across the WHOLE video -- the point of this cache.
        idx = torch.as_tensor(
            subsample_frame_indices(track_boxes.shape[0], args.max_frames),
            dtype=torch.long, device=device,
        )
        boxes_sub = track_boxes[idx]                                   # (t, N, 4)
        present = (boxes_sub != sentinel.to(boxes_sub)).any(dim=-1)    # (t, N)
        coords = boxes_sub.clamp(1e-6, 1 - 1e-6)
        coord_logits = torch.log(coords / (1 - coords))
        obj_logits = torch.logit(track_frame_scores[idx].clamp(1e-6, 1 - 1e-6))
        box_logits = torch.cat([coord_logits, obj_logits.unsqueeze(-1)], dim=-1)
        feats = track_features_from_boxes(box_logits, present).cpu()   # (t, N, F)

        if dense_head is not None:
            # Only the SUBSAMPLED frames are needed, so DenseHead runs on
            # those alone rather than all ~300 -- the per-frame confidence
            # map is used exactly where a cached feature is written.
            #
            # CHUNKED over --depth-conf-chunk frames. Running all
            # --max-frames (64) through the aggregator in ONE call needs a
            # 258 GiB attention matrix at patch_size 16 / resolution 512
            # (65856 tokens, global attention is O(tokens^2), and autocast
            # is disabled here so it is fp32). Measured as a 268 GiB OOM on
            # a 23 GiB rtx6k by probe_aggregator_regression.py, which was
            # the first caller in the repo to pass --with-depth-conf.
            #
            # Depth confidence is per-frame, so chunking changes only the
            # aggregator's temporal context, not the output shape. The
            # default chunk is --window-size, matching the context the box
            # features these are concatenated with were computed under.
            sub_images = images[idx]
            chunk = max(1, args.depth_conf_chunk)
            conf_parts = []
            for c0 in range(0, sub_images.shape[0], chunk):
                ci = sub_images[c0:c0 + chunk]
                _pt, agg_list, pts = frames_to_patch_tokens(
                    model.aggregator, ci, return_aggregator_outputs=True,
                )
                with torch.autocast(device_type="cuda", enabled=False):
                    _depth, dconf = dense_head(
                        agg_list, images=ci.unsqueeze(0), patch_token_start=pts,
                    )
                conf_parts.append(dconf[0])
                del agg_list, _pt, _depth, dconf
            depth_conf_all = torch.cat(conf_parts, dim=0)
            del conf_parts
            dc = depth_conf_features(
                depth_conf_all, boxes_sub.clamp(0, 1), present,
            )                                                           # (t, N, D)
            del depth_conf_all
            feats = torch.cat([feats, dc.cpu()], dim=-1)

        if args.with_appearance:
            # _run_windowed_inference does not surface per-track query
            # embeddings (it averages BOXES across overlapping windows, and
            # an embedding has no comparable averaging semantics), so
            # appearance is gathered in a second pass here: re-run the
            # windows that cover each subsampled frame and read that
            # track's own query slot. A track's slot is identified by the
            # query index whose predicted box best matches the assembled
            # track at that frame -- the same correspondence the assembly
            # itself used, recovered after the fact.
            appearance = _gather_appearance(
                model, images, idx, track_boxes, present,
                patch_h=images.shape[-2] // CONFIG.model.patch_size,
                patch_w=images.shape[-1] // CONFIG.model.patch_size,
                window_size=args.window_size, seed=args.appearance_seed,
            )                                                           # (t, N, A)
            feats = torch.cat([feats, appearance.cpu()], dim=-1)

        # A track earns a place if it has EITHER supervision signal. Under
        # --require-target the continuous one is mandatory, which is what a
        # pure regression cache wants; otherwise a labelled track with no
        # target is still cached (target NaN) so one cache serves both heads.
        if args.require_target:
            keep = [i for i in range(num_tracks) if np.isfinite(track_targets[i])]
        else:
            keep = [i for i in range(num_tracks)
                    if labels[i] >= 0 or args.unmatched_as_negative
                    or np.isfinite(track_targets[i])]
        if not keep:
            # "none labelled" has THREE very different causes and they need
            # different fixes, so name which one happened. Getting this
            # wrong costs a whole rebuild: a frame-count mismatch drops
            # 100% of tracks and looks exactly like a too-strict
            # --match-iou, but no IoU threshold can fix it.
            n_gt = int(gt_np.shape[0])
            if n_gt == 0:
                why = "no GT annotations for this video"
                n_no_gt += 1
            elif iou_m.shape[1] == 0:
                why = (f"GT/frame-count MISMATCH: annotations have "
                       f"{gt_np.shape[1]} frames, inference produced "
                       f"{track_boxes.shape[0]} -- no matching was even "
                       f"attempted")
            else:
                why = (f"best track<->GT IoU {float(iou_m.max()):.3f} < "
                       f"--match-iou {args.match_iou} ({n_gt} GT)")
                n_low_iou += 1
            print(f"[{vi+1}/{len(videos)}] video_{v['id']}: {num_tracks} "
                  f"tracks, none labelled -- {why}")
            n_none_labelled += 1
            continue

        # -1 means "no binary label". It is coerced to 0 ONLY under
        # --unmatched-as-negative, where calling an unmatched track negative
        # is the explicit intent. A track kept purely because it resolved a
        # continuous target must NOT also be handed a fabricated negative:
        # it would train the binary head on an object nobody rejected.
        # Preserved as -1 so the binary trainer can mask it out, exactly as
        # the regression trainer masks NaN targets.
        out_labels = np.array(
            [0 if (labels[i] < 0 and args.unmatched_as_negative) else labels[i]
             for i in keep], dtype=np.int64)

        # PER-TRACK PROVENANCE. labels[] is one bit, but the rejection it
        # encodes is not one thing: the two pipelines merged into this repo
        # reject through different mechanisms (measured: Nymeria 86%
        # judge_rejected / 14% gated_out_step6, synthetic 10% / 90%) and
        # accept at 65.2% vs 27.9%. A head trained on the union is partly
        # predicting WHICH PIPELINE a row came from, which no box,
        # appearance or depth feature can reveal. Recording the originating
        # stage and source per track lets the trainer select a coherent
        # subpopulation (see train_track_class.py --label-mode) without
        # rebuilding the cache again.
        #
        # matched_gt[i] indexes into this video's annotation list, so the
        # stage travels from objects.jsonl -> annotations.json ->
        # here. Unmatched tracks (matched_gt < 0, only present under
        # --unmatched-as-negative) have no annotation and so no stage.
        track_stages, track_sources = [], []
        for i in keep:
            gi = int(matched_gt[i])
            ann = video_anns[gi] if 0 <= gi < len(video_anns) else None
            track_stages.append((ann or {}).get("stage_reached"))
            track_sources.append((ann or {}).get("source"))

        torch.save({
            "video_id": v["id"],
            "stages": track_stages,                                    # (K,) str|None
            "sources": track_sources,                                  # (K,) str|None
            "features": feats[:, keep].contiguous(),                   # (t, K, F)
            "labels": torch.from_numpy(out_labels),                    # (K,)
            # (K,) float32, NaN where no continuous target resolved. The
            # trainer must mask on isfinite -- NaN in a loss silently
            # poisons every gradient in the batch, not just its own row.
            "targets": torch.from_numpy(track_targets[keep]),
            "target_field": args.target_field if targets_by_key is not None else None,
            "gt_iou": torch.from_numpy(best_ious[keep]),               # (K,)
            "matched_gt": torch.from_numpy(matched_gt[keep]),
            "num_frames": int(track_boxes.shape[0]),
            "frame_indices": idx.cpu(),
            "feature_dim": int(feats.shape[-1]),
            "with_appearance": bool(args.with_appearance),
            "with_depth_conf": bool(args.with_depth_conf),
            "appearance_seed": args.appearance_seed if args.with_appearance else None,
        }, out_path + ".tmp")
        # Atomic rename: a task killed mid-write leaves only the .tmp, so
        # --skip-existing never mistakes a truncated file for a finished one.
        os.replace(out_path + ".tmp", out_path)

        # Drop this video's GPU tensors now that everything is on disk.
        # These are individually small (track_boxes for a 2000-frame,
        # 50-track video is ~1.5 MiB), so this is hygiene rather than the
        # OOM fix -- it keeps the allocator's free list tidy between videos.
        del boxes_sub, coords, coord_logits, obj_logits, box_logits
        del track_boxes, track_frame_scores, present, idx, feats
        if device.type == "cuda":
            # Return cached-but-unused blocks to the driver. The OOM reported
            # 2.01 GiB "reserved but unallocated" -- fragmentation on top of
            # the real cause. Called per video, not per window: it
            # synchronizes, so doing it in the inner loop would be slow.
            torch.cuda.empty_cache()

        n_pos = int((out_labels == 1).sum()); n_neg = int((out_labels == 0).sum())
        n_unm = int(sum(1 for i in keep if labels[i] < 0))
        n_nolabel = int((out_labels < 0).sum())
        kept_targets = track_targets[keep]
        n_tgt = int(np.isfinite(kept_targets).sum())
        tot_kept += len(keep); tot_pos += n_pos; tot_neg += n_neg; tot_unmatched += n_unm
        tot_targets += n_tgt
        target_vals.extend(float(x) for x in kept_targets[np.isfinite(kept_targets)])
        tgt_str = f", {n_tgt} w/target" if targets_by_key is not None else ""
        if n_nolabel:
            tgt_str += f", {n_nolabel} unlabelled"
        print(f"[{vi+1}/{len(videos)}] video_{v['id']}: {num_tracks} tracks -> "
              f"{len(keep)} cached ({n_pos} pos, {n_neg} neg, {n_unm} unmatched"
              f"{tgt_str}), {gt_np.shape[0]} GT")

    if n_skipped:
        print(f"\nskipped {n_skipped} video(s) already cached (--skip-existing)")
    if n_unresolved:
        # Loud, because the most likely cause is a --frames-subpath that does
        # not match the one build_annotations.py used, which would show up as
        # EVERY video unresolved and an empty cache that still exits 0.
        print(f"\nWARNING: {n_unresolved} video(s) had no frame directory under "
              f"{args.dataset_root}/batch_*/{args.frames_subpath}/")
        if n_unresolved == len(videos):
            print("  ALL videos unresolved -- --frames-subpath is almost "
                  "certainly wrong for this tree. Check what "
                  "build_annotations.py was given.")
    print(f"\nDone. {tot_tracks} tracks assembled, {tot_kept} cached "
          f"({tot_pos} accepted, {tot_neg} rejected, {tot_unmatched} unmatched-as-negative)")
    print(f"  dropped (no GT correspondence): {tot_tracks - tot_kept}")
    if targets_by_key is not None:
        pct = 100.0 * tot_targets / tot_kept if tot_kept else 0.0
        print(f"  with continuous target: {tot_targets}/{tot_kept} ({pct:.1f}%)")
        if target_vals:
            tv = np.asarray(target_vals, dtype=np.float64)
            print(f"  target '{args.target_field}': min {tv.min():.3f} "
                  f"max {tv.max():.3f} mean {tv.mean():.3f} std {tv.std():.3f}")
        if tot_targets == 0 and tot_kept:
            # The failure this guards is specific and quiet: keys that never
            # match produce a cache full of NaN targets that trains to a
            # constant and reports a plausible-looking loss.
            print("\n  *** NO TRACK RESOLVED A TARGET. The join keys do not match "
                  "the joined table -- check batch_id/video_name spelling before "
                  "training anything on this cache. ***")
    if n_none_labelled:
        print(f"\n  none-labelled breakdown: {n_no_gt} video(s) with NO GT "
              f"annotations, {n_low_iou} below --match-iou {args.match_iou}")
    if tot_tracks and tot_kept == 0:
        # Zero cached is only a FAILURE when videos that HAVE GT failed to
        # match. A shard whose remaining videos simply are not covered by
        # annotations.json correctly caches nothing -- saying "FAILURE"
        # there sends you debugging a working build.
        if n_low_iou == 0 and n_no_gt:
            print(f"\n  Nothing cached, but nothing is wrong: all {n_no_gt} "
                  f"remaining video(s) have no GT annotations.")
            print("  Those videos can never contribute tracks. This shard is "
                  "complete.")
        else:
            print("\n  *** NOTHING WAS CACHED, and videos WITH GT failed to match. ***")
            print(f"  {n_low_iou} video(s) had GT but no track cleared "
                  f"--match-iou {args.match_iou}.")
            print("  If 'GT/frame-count MISMATCH' appears above, annotations.json")
            print("  describes a different frame set than --frames-subpath points")
            print("  at and no --match-iou value will fix it. Otherwise phase 1's")
            print("  boxes genuinely missed the GT objects on these videos.")
    if tot_kept:
        print(f"  class balance: {tot_pos/tot_kept:.1%} positive")
    print(f"  -> {args.output_dir}")


if __name__ == "__main__":
    main()

