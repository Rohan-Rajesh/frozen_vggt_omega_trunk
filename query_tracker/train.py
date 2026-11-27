"""
Training loop for QueryTracker: frozen VGGT-Omega aggregator + QueryHead,
trained with VideoSetCriterion (L1 + GIoU box regression for matched
queries, per-frame occupancy BCE on box_head's objectness, and per-track
reconstructability BCE on TrackClassHead -- see query_head.py's
"OBJECTNESS, NOT RECONSTRUCTABILITY" for why those last two are separate),
matched via
ConsistentHungarianMatcher, and the AdamW + two-stage warmup-poly schedule
from query_tracker/optim.py.

This model predicts BOUNDING BOXES, not pixel-wise masks -- see
query_head.py's module docstring, "BOX REGRESSION, NOT MASK PREDICTION",
for the full rationale. EoMT-style masked attention/mask-annealing and the
DenseHead depth-fusion feature (both mask-specific) were removed alongside
the mask branch itself; there is no `--use-dense-head-for-masks` flag or
mask-annealing schedule in this version.

Gradient accumulation, not true batching
-----------------------------------------
Videos in a batch have different (H, W) (aspect-ratio-preserving resize per
video, see ytvis_dataloader.py), so they can't share one aggregator/
QueryHead forward call as a single stacked tensor without a padding-mask
rewrite of the aggregator's attention -- out of scope for now (see the
VidEoMT integration notes in memory). Instead, each video gets its own
forward+backward pass, and `--effective-batch-size` videos' worth of
gradients are accumulated before one optimizer.step().

The #1 correctness trap with this approach: VideoSetCriterion's losses are
each normalized by a running total -- `num_masks` (total GT track count) for
loss_bbox/loss_giou, `num_empty_masks` (total unmatched-query count) for
loss_objectness's empty-query term -- *inside* the loss, before backward(). If
each video's backward() call uses its own LOCAL normalizer, summing
gradients across an accumulation window computes sum(loss_i / norm_i), NOT
sum(loss_i) / sum(norm_i) -- these differ whenever norm_i varies across
videos in the window (e.g. one video with 1 track, another with 8), and
only the latter matches what a true batched loss would produce.

Fix: a two-pass accumulation window. Pass 1 peeks at every video's `boxes`
tensor (already loaded by the dataloader -- no model forward needed) to
compute BOTH window-wide totals upfront (num_masks directly, num_empty_masks
via VideoSetCriterion.num_empty_masks_for -- both computable with no forward
pass, see that method's docstring). Pass 2 runs one forward+backward per
video, passing those SAME fixed totals into VideoSetCriterion.forward(...,
num_masks=..., num_empty_masks=...) instead of letting either default to
each video's own count. This exactly reproduces the gradient a true batched
loss would produce, while still only ever holding one video's forward-pass
activations in memory at a time.

Multi-GPU (DDP)
----------------
Launch with `torchrun --nproc_per_node=<num_gpus> -m query_tracker.train
<args>` to train on multiple GPUs via DistributedDataParallel -- one process
per GPU, each with its own model replica, gradients synced via all-reduce.
Running `python -m query_tracker.train` directly (no torchrun) still works
unchanged and trains on a single device, same as before.

`--effective-batch-size` is a GLOBAL count (total videos per optimizer.step,
matching VidEoMT's own convention), not per-GPU: with
`--effective-batch-size 8` on 4 GPUs, each rank accumulates 2 videos per
window, not 8 (world_size=1 -- the no-torchrun case -- reduces to today's
single-process behavior exactly). This means the SAME two-pass
normalization trap that motivated `num_masks` sharing applies again, one
level up: `window_num_masks` must be computed over the FULL global window
(all ranks' videos combined, via all-reduce), not just each rank's local
slice -- otherwise DDP's gradient all-reduce (a SUM across ranks) would
combine gradients that were each normalized against a different, rank-local
total, which is the exact same sum(loss_i/norm_i) != sum(loss_i)/sum(norm_i)
bug in a different guise.

Gradients are only synced once per optimizer step (via `model.no_sync()`
for every backward() except the window's last), not once per video --
DDP's default is to all-reduce on every backward() call, which would be
correct but waste world_size-1 extra all-reduces per accumulation window.
"""

import argparse
import datetime
import os
import time
import warnings
from collections import deque

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from query_tracker.config import CONFIG
from query_tracker.criterion import VideoSetCriterion
from query_tracker.consistent_matcher import ConsistentHungarianMatcher
from query_tracker.eval import run_evaluation
from query_tracker.matcher import generalized_box_iou, box_cxcywh_to_xyxy
from query_tracker.optim import build_optimizer, build_scheduler
from query_tracker.postprocess import objectness_scores
from query_tracker.query_tracker import _FROZEN_SUBMODULE_PREFIXES, QueryTracker
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL, YTVISDataset, collate_fn


def _to_device(sample: dict, device: torch.device) -> dict:
    return {
        **sample,
        "image": sample["image"].to(device),
        "boxes": sample["boxes"].to(device),
        "labels": sample["labels"].to(device),
    }


def _is_distributed() -> bool:
    """True iff launched via torchrun (which sets these env vars)."""
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def _setup_distributed(device: torch.device) -> tuple[int, int, int]:
    """Initializes the process group (NCCL for CUDA, gloo otherwise) and
    returns (rank, local_rank, world_size). No-ops (returns (0, 0, 1)) if
    not launched via torchrun -- see _is_distributed."""
    if not _is_distributed():
        return 0, 0, 1

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if device.type == "cuda":
        visible = torch.cuda.device_count()
        if local_rank >= visible:
            raise RuntimeError(
                f"torchrun launched local_rank={local_rank} (world_size={world_size}), but only "
                f"{visible} CUDA device(s) are visible on this node. --nproc_per_node must match "
                f"the number of GPUs actually allocated to this job (check your SLURM --gres/--gpus "
                f"request against $SLURM_GPUS_ON_NODE or `nvidia-smi -L`)."
            )

    backend = "nccl" if device.type == "cuda" else "gloo"
    # Default NCCL collective timeout (10 min) is far too short for this
    # training loop's actual usage: periodic eval (see _run_periodic_eval's
    # call site) runs ONLY on rank 0, while every other rank waits at the
    # _barrier() right after it -- on a large validation set, single-
    # process, unbatched, that wait can exceed 10 minutes, and the NCCL
    # watchdog aborts the whole job with an ALLREDUCE/barrier timeout. A
    # long fixed timeout is safe here since it only bounds how long a
    # genuinely-hung run keeps consuming GPU allocation before failing, not
    # normal per-step training latency (each individual training step's own
    # collectives -- DDP gradient sync -- complete in well under a second).
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(hours=6))
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def _split_window_size(effective_batch_size: int, world_size: int, rank: int) -> int:
    """Splits a GLOBAL effective_batch_size as evenly as possible across
    ranks -- e.g. 8 videos over 4 ranks -> 2 each; 10 over 4 -> [3,3,2,2]
    (earlier ranks get the remainder, rather than requiring exact
    divisibility)."""
    base, remainder = divmod(effective_batch_size, world_size)
    return base + (1 if rank < remainder else 0)


def _all_reduce_sum(value: float, device: torch.device) -> float:
    if not dist.is_available() or not dist.is_initialized():
        return value
    tensor = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item()


@torch.no_grad()
def _matcher_quality_stats(matcher: torch.nn.Module, outputs: dict, targets: list[dict]) -> dict:
    """Runs the SAME matcher call criterion.forward makes internally (cheap,
    @torch.no_grad(), no side effects) purely for diagnostics: how good are
    the query<->GT assignments the matcher is actually producing (box
    L1/GIoU cost only, see consistent_matcher.py -- matching itself stays
    box-only even with the classifier back, see that module's docstring)?

    Reports objectness_scores (postprocess.py -- box_head's objectness
    sigmoid output, what keep_threshold gates on at inference) for both
    matched and unmatched queries. A poor objectness score on a genuinely
    well-matched (high-IoU) query is a training-health red flag; a high
    objectness score on UNMATCHED queries (the vast majority) would mean
    eval-time inference (which scores/keeps every query independently, no
    matcher involved) is flooding results with candidate false positives
    regardless of matched-query quality.

    NOTE this is OCCUPANCY, not reconstructability -- the latter is scored
    per assembled track by TrackClassHead and is not observable from a
    single training clip's per-query logits (see query_head.py's
    "OBJECTNESS, NOT RECONSTRUCTABILITY").

    Returns {} if the clip has zero GT tracks (nothing to match).
    """
    indices = matcher(outputs, targets)
    pred_idx, gt_idx = indices[0]

    all_box_logits = outputs["box_logits"][0]  # (T, num_queries, 5)
    num_queries = all_box_logits.shape[1]
    all_class_score = objectness_scores(all_box_logits)  # (num_queries,)

    unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=all_class_score.device)
    if pred_idx.numel() > 0:
        unmatched_mask[pred_idx] = False
    unmatched_class_score = all_class_score[unmatched_mask]

    stats = {
        "num_unmatched": int(unmatched_mask.sum()),
        "unmatched_class_score_mean": unmatched_class_score.mean().item() if unmatched_class_score.numel() else float("nan"),
        "unmatched_class_score_max": unmatched_class_score.max().item() if unmatched_class_score.numel() else float("nan"),
        "unmatched_frac_above_keep_threshold": (
            (unmatched_class_score > CONFIG.eval.keep_threshold).float().mean().item()
            if unmatched_class_score.numel() else float("nan")
        ),
    }

    if pred_idx.numel() == 0:
        return stats

    pred_boxes = all_box_logits[:, pred_idx, :4].sigmoid()  # (T, num_matched, 4)
    gt_boxes = targets[0]["boxes"][gt_idx].to(pred_boxes.device)  # (num_matched, T, 4)
    gt_boxes = gt_boxes.transpose(0, 1)  # (T, num_matched, 4)

    sentinel = torch.as_tensor(ABSENT_BOX_SENTINEL, dtype=gt_boxes.dtype, device=gt_boxes.device)
    present = (gt_boxes != sentinel).any(dim=-1)  # (T, num_matched)

    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)
    # generalized_box_iou is pairwise (N, M) -- take the diagonal per
    # (frame, query) pair rather than a full cross comparison, matching
    # what _matcher_quality_stats needs: each matched query's IoU against
    # ITS OWN matched GT track only, not every other track too.
    num_frames, num_matched = pred_boxes.shape[:2]
    iou_per_frame_query = torch.zeros(num_frames, num_matched, device=pred_boxes.device)
    for t in range(num_frames):
        iou_t = generalized_box_iou(pred_xyxy[t], gt_xyxy[t]).diagonal().clamp(min=0)
        iou_per_frame_query[t] = iou_t
    iou_per_frame_query = torch.where(present, iou_per_frame_query, torch.zeros_like(iou_per_frame_query))
    present_count = present.sum(dim=0).clamp(min=1).float()  # (num_matched,)
    iou = iou_per_frame_query.sum(dim=0) / present_count  # (num_matched,) -- mean over PRESENT frames only

    matched_class_score = all_class_score[pred_idx]  # (num_matched,)

    stats.update({
        "num_matched": int(pred_idx.numel()),
        "iou_min": iou.min().item(),
        "iou_mean": iou.mean().item(),
        "iou_max": iou.max().item(),
        "matched_class_score_mean": matched_class_score.mean().item(),
    })
    return stats


def train(
    train_root_path: str = CONFIG.train.train_root_path,
    test_root_path: str = CONFIG.train.test_root_path,
    vggt_checkpoint_path: str = CONFIG.train.vggt_checkpoint_path,
    videomt_checkpoint_path: str = CONFIG.train.videomt_checkpoint_path,
    output_dir: str = "./query_tracker_out",
    effective_batch_size: int = CONFIG.train.effective_batch_size,
    max_iters: int = CONFIG.train.max_iters,
    num_frames: int = CONFIG.data.num_frames,
    image_resolution: int = CONFIG.data.image_resolution,
    patch_size: int = CONFIG.model.patch_size,
    device: str = CONFIG.train.device,
    log_every: int = CONFIG.train.log_every,
    checkpoint_every: int = CONFIG.train.checkpoint_every,
    eval_every: int = CONFIG.train.eval_every,
    resume_checkpoint: str | None = None,
    finetune_checkpoint: str | None = None,
    finetune_iters: int = CONFIG.train.finetune_iters,
    finetune_lr: float = CONFIG.optim.finetune_lr,
    freeze_box_branch: bool = False,
    discard_class_head: bool = False,
) -> None:
    if resume_checkpoint and finetune_checkpoint:
        raise ValueError("--resume-checkpoint and --finetune-checkpoint are mutually exclusive")
    if discard_class_head and not finetune_checkpoint:
        raise ValueError("--discard-class-head requires --finetune-checkpoint")
    # NOTE: --discard-class-head + --freeze-box-branch used to be rejected as
    # contradictory. Under the current two-phase design it is NOT: freezing a
    # warm-started box branch and training a fresh track_class_head on top of
    # it IS phase 2 (see query_tracker.py's freeze_box_branch). The flag is
    # also now largely redundant for a pre-redesign checkpoint, which has no
    # track_class_head keys to discard in the first place.
    if finetune_checkpoint:
        if finetune_iters <= 0:
            raise ValueError("finetune_iters must be positive")
        if finetune_lr <= 0:
            raise ValueError("finetune_lr must be positive")
        # Fine-tuning is a new short run, not continuation of the old global
        # step/LR schedule.
        max_iters = finetune_iters

    device = torch.device(device)
    rank, local_rank, world_size = _setup_distributed(device)
    is_main = rank == 0
    if device.type == "cuda" and world_size > 1:
        device = torch.device("cuda", local_rank)

    raw_model = QueryTracker(
        checkpoint_path=vggt_checkpoint_path,
        patch_size=patch_size,
        # Full model checkpoints supersede the VidEoMT-only warm start.
        query_head_checkpoint_path=(
            None if (resume_checkpoint or finetune_checkpoint)
            else (videomt_checkpoint_path or None)
        ),
    ).to(device)
    if finetune_checkpoint:
        _load_finetune_checkpoint(
            raw_model,
            finetune_checkpoint,
            device,
            verbose=is_main,
            discard_class_head=discard_class_head,
        )
    if freeze_box_branch:
        # Class-head-only fine-tune stage: freeze everything upstream of
        # class_head (q/query_updater/blocks/box_head), leaving only
        # class_head trainable. build_optimizer's get_llrd_param_groups
        # already filters by requires_grad, so this alone is sufficient to
        # exclude the frozen params from optimization -- no optimizer changes
        # needed. Must run before build_optimizer() below.
        raw_model.freeze_box_branch()
        if is_main:
            print("freeze_box_branch: query_head.q/query_updater/blocks/projection/box_head "
                  "frozen; only track_class_head remains trainable")

    model = raw_model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DistributedDataParallel(
            raw_model, find_unused_parameters=False, **ddp_kwargs
        )

    matcher = ConsistentHungarianMatcher()
    # PHASE SELECTION. freeze_box_branch is what distinguishes phase 2 (train
    # the clip-level reconstructability head on a fixed, already-trained box
    # branch) from phase 1 (train the box branch itself). The loss set must
    # follow: leaving the phase-1 default ["boxes", "objectness"] active
    # while the box branch is frozen would give track_class_head ZERO
    # gradient and silently train nothing at all, which is why this is
    # derived from the freeze flag rather than left to config.
    if freeze_box_branch:
        criterion_losses = ["track_class"]
    else:
        criterion_losses = list(CONFIG.criterion.losses)
    criterion = VideoSetCriterion(matcher=matcher, losses=criterion_losses).to(device)
    if "track_class" in criterion_losses:
        # Plain reference, not a registered submodule -- raw_model already
        # owns the head, so registering it on the criterion too would
        # double-count it in optimizers/checkpoints (see
        # VideoSetCriterion.set_track_class_head).
        criterion.set_track_class_head(raw_model.track_class_head)
    if is_main:
        phase = "PHASE 2 (track-class head only)" if freeze_box_branch else "PHASE 1 (box branch)"
        print(f"{phase}: losses={criterion_losses}", flush=True)

    # Captures output_queries (query_head.norm's output -- see query_head.py's
    # run_l2_blocks, where self.norm is applied once per L2 block, so within
    # one frame's forward pass the LAST call is the final block's, i.e. the
    # frame's output_queries) for diagnostics -- kept from the class-collapse
    # investigation (see criterion.py's module docstring) as a general
    # representation-health check: a degenerate/collapsed output_queries
    # (e.g. every query converging to the same vector) would show up here
    # as a large shared/per-query-deviation ratio, independent of whatever
    # currently consumes output_queries downstream (box_head/class_head).
    last_output_queries_stats = {}

    def _capture_output_queries(module, args, output):
        output_queries = output.detach()  # (B, num_queries, query_dim)
        last_output_queries_stats["norm"] = output_queries.norm().item()
        last_output_queries_stats["std"] = output_queries.std().item()
        last_output_queries_stats["has_nan"] = bool(torch.isnan(output_queries).any())
        last_output_queries_stats["has_inf"] = bool(torch.isinf(output_queries).any())

        # Shared (across-query mean) vs per-query-deviation decomposition --
        # tests whether output_queries has collapsed to a shared/DC component
        # (e.g. inherited from Q^lrn / self.q.weight, the SAME fixed
        # embedding for every training clip) rather than carrying genuine
        # per-query information. A large, growing shared_norm relative to
        # per_query_deviation_norm indicates collapse -- see the
        # class-collapse investigation in memory (a real run once reached a
        # shared/per_query ratio of ~60000x under a bad loss configuration).
        shared_component = output_queries.mean(dim=1, keepdim=True)  # (B, 1, query_dim)
        per_query_deviation = output_queries - shared_component
        last_output_queries_stats["shared_norm"] = shared_component.norm().item()
        last_output_queries_stats["per_query_deviation_norm"] = per_query_deviation.norm(dim=-1).mean().item()

    raw_model.query_head.norm.register_forward_hook(_capture_output_queries)

    dataset = YTVISDataset(
        os.path.join(train_root_path, "annotations.json"),
        os.path.join(train_root_path, "frames"),
        num_frames=num_frames,
        is_train=True,
        image_resolution=image_resolution,
        patch_size=patch_size,
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=CONFIG.data.num_workers,
        collate_fn=collate_fn,
        drop_last=True,
    )

    optimizer = build_optimizer(
        raw_model,
        base_lr=finetune_lr if finetune_checkpoint else CONFIG.optim.base_lr,
    )
    scheduler = build_scheduler(optimizer, max_iters=max_iters)
    step = 0
    if resume_checkpoint:
        step = _load_training_checkpoint(
            raw_model,
            optimizer,
            scheduler,
            resume_checkpoint,
            device,
            verbose=is_main,
        )

    # effective_batch_size is GLOBAL (total videos per optimizer.step across
    # all ranks); each rank accumulates its own share, see _split_window_size.
    local_window_size = _split_window_size(effective_batch_size, world_size, rank)

    data_iter = _infinite(dataloader, sampler)
    run_start_step = step
    train_start = time.perf_counter()

    # Rolling window of matched-query IoU readings, ACROSS steps (not just
    # the single last-local-video snapshot _matcher_quality_stats reports
    # each log_every steps) -- individual snapshots are noisy (often only
    # 1-2 matched queries per logged video, see _matcher_quality_stats), so
    # a trend claim based on a handful of chat-pasted log lines can be
    # misleading. This smooths over ROLLING_WINDOW matched videos (not
    # steps -- "no GT tracks in this clip" logs don't push anything into
    # the deque) so the printed rolling mean reflects many more matched-
    # query observations than a single [diag] line does.
    ROLLING_WINDOW = 200
    rolling_iou = deque(maxlen=ROLLING_WINDOW)

    while step < max_iters:
        local_window = [_to_device(next(data_iter), device) for _ in range(local_window_size)]

        # Pass 1: window-wide num_masks/num_empty_masks normalizers.
        # Computed locally with no model forward, then all-reduced across
        # ranks so every rank normalizes against the SAME global total --
        # see module docstring for why this must span ranks, not just each
        # rank's local videos.
        local_num_masks = sum(sample["boxes"].shape[0] for sample in local_window)
        local_num_empty_masks = criterion.num_empty_masks_for(
            num_queries=raw_model.query_head.num_queries,
            targets=[{"boxes": sample["boxes"]} for sample in local_window],
        )
        window_num_masks = max(_all_reduce_sum(local_num_masks, device), 1)
        window_num_empty_masks = max(_all_reduce_sum(local_num_empty_masks, device), 1)

        optimizer.zero_grad(set_to_none=True)
        window_losses = {k: 0.0 for k in criterion.weight_dict}
        last_box_logits = None
        last_match_quality = {}

        # Pass 2: one forward+backward per LOCAL video, sharing the
        # GLOBAL normalizer. DDP syncs gradients (all-reduce) automatically
        # on backward() -- no_sync() suppresses that for every video except
        # the window's last, so ranks sync once per optimizer step (matching
        # a true batched call) instead of once per video.
        for i, sample in enumerate(local_window):
            patch_h = sample["height"] // patch_size
            patch_w = sample["width"] // patch_size

            is_last_in_window = i == len(local_window) - 1
            sync_context = (
                model.no_sync() if (world_size > 1 and not is_last_in_window) else _null_context()
            )
            with sync_context:
                outputs = model(sample["image"], patch_h, patch_w)
                last_box_logits = outputs["box_logits"].detach()
                targets = [{"boxes": sample["boxes"], "labels": sample["labels"]}]

                if is_last_in_window:
                    last_match_quality = _matcher_quality_stats(matcher, outputs, targets)
                    if "iou_mean" in last_match_quality:
                        rolling_iou.append(last_match_quality["iou_mean"])

                losses = criterion(
                    outputs, targets, num_masks=window_num_masks, num_empty_masks=window_num_empty_masks
                )
                weighted = sum(criterion.weight_dict[k] * v for k, v in losses.items())
                # Divide by the GLOBAL effective_batch_size (not local_window_size)
                # so gradients summed via DDP's all-reduce across ranks match what a
                # single true-batched loss.backward() over the whole global window
                # would produce -- same reasoning as the single-GPU case, extended
                # across ranks: DDP's all-reduce SUMS each rank's local gradient sum,
                # so each video's contribution must already be pre-divided by the
                # full global count, not just this rank's local count.
                (weighted / effective_batch_size).backward()

            for k, v in losses.items():
                window_losses[k] += v.item() / effective_batch_size

        torch.nn.utils.clip_grad_norm_(
            [p for p in raw_model.parameters() if p.requires_grad], max_norm=CONFIG.optim.grad_clip_max_norm
        )

        # box_head/class_head diagnostics, captured BEFORE optimizer.step()
        # (which would otherwise update the weights out from under this
        # snapshot) -- "is training actually progressing" visibility for
        # both prediction heads.
        box_head_weight_norm = sum(
            p.detach().norm().item() ** 2 for p in raw_model.query_head.box_head.parameters()
        ) ** 0.5
        box_head_grad_norm = sum(
            p.grad.detach().norm().item() ** 2
            for p in raw_model.query_head.box_head.parameters()
            if p.grad is not None
        ) ** 0.5
        class_head_weight_norm = sum(
            p.detach().norm().item() ** 2 for p in raw_model.track_class_head.parameters()
        ) ** 0.5
        class_head_grad_norm = sum(
            p.grad.detach().norm().item() ** 2
            for p in raw_model.track_class_head.parameters()
            if p.grad is not None
        ) ** 0.5
        track_class_input_proj_norm = raw_model.track_class_head.input_proj.weight.detach().norm().item()
        track_class_cls_token_norm = raw_model.track_class_head.cls_token.detach().norm().item()
        # query_updater is a plain Linear applied to Q_{t-1} in fuse_queries
        # (Q_t^F = query_updater(Q_{t-1}) + Q^lrn) -- its bias is a candidate
        # source of a growing shared/DC component in output_queries: a
        # Linear layer's bias is EXACTLY a shared, input-independent additive
        # term, injected fresh every frame and compounding across a clip's T
        # frames. See the class-collapse investigation in memory.
        query_updater_bias_norm = raw_model.query_head.query_updater.bias.detach().norm().item()
        query_updater_weight_norm = raw_model.query_head.query_updater.weight.detach().norm().item()
        q_lrn_norm = raw_model.query_head.q.weight.detach().norm().item()
        if last_box_logits is not None:
            # Per-frame-per-query occupancy on the last local video.
            # last_box_logits is (B, T, Q, 5) with B=1 in practice (see
            # QueryTracker's forward docstring).
            per_frame_objectness = last_box_logits[0, ..., 4].sigmoid()  # (T, Q)
            diag_min, diag_mean, diag_max = (
                per_frame_objectness.min().item(),
                per_frame_objectness.mean().item(),
                per_frame_objectness.max().item(),
            )
            # Per-QUERY occupancy, time-averaged -- what keep_threshold
            # actually gates on at inference (postprocess.py).
            class_scores = objectness_scores(last_box_logits[0])  # (Q,)
            class_diag_min, class_diag_mean, class_diag_max = (
                class_scores.min().item(), class_scores.mean().item(), class_scores.max().item()
            )
        else:
            diag_min = diag_mean = diag_max = float("nan")
            class_diag_min = class_diag_mean = class_diag_max = float("nan")

        optimizer.step()
        scheduler.step()

        # window_losses currently holds each rank's LOCAL share of the total
        # (each video divided by the global effective_batch_size already, so
        # summing across ranks -- not averaging -- gives the true global mean).
        for k in window_losses:
            window_losses[k] = _all_reduce_sum(window_losses[k], device)

        if is_main and step % log_every == 0:
            lr = optimizer.param_groups[0]["lr"]
            total_loss = sum(window_losses.values())
            elapsed = time.perf_counter() - train_start
            per_iter = elapsed / (step - run_start_step + 1)
            eta = datetime.timedelta(seconds=int(per_iter * (max_iters - step - 1)))
            # Only the ACTIVE losses are populated (phase 1 vs phase 2, see
            # criterion_losses above), so format whichever are present
            # rather than hardcoding a fixed set.
            loss_parts = "  ".join(
                f"{name} {window_losses[name]:.4f}"
                for name in ("loss_bbox", "loss_giou", "loss_objectness", "loss_track_class")
                if name in window_losses
            )
            print(
                f"iter {step:6d}/{max_iters}  eta {eta}  "
                f"total_loss {total_loss:.4f}  "
                f"{loss_parts}  "
                f"lr {lr:.3e}  "
                f"world_size {world_size}",
                flush=True,
            )
            print(
                f"    [diag] box_head weight_norm {box_head_weight_norm:.4f}  "
                f"grad_norm {box_head_grad_norm:.6f}  "
                f"objectness(min/mean/max on last local video) "
                f"{diag_min:.4f}/{diag_mean:.4f}/{diag_max:.4f}",
                flush=True,
            )
            print(
                f"    [diag] track_class_head weight_norm {class_head_weight_norm:.4f}  "
                f"grad_norm {class_head_grad_norm:.6f}  "
                f"input_proj_w_norm {track_class_input_proj_norm:.4f}  "
                f"cls_token_norm {track_class_cls_token_norm:.4f}  "
                f"objectness(min/mean/max per-query, time-avg) "
                f"{class_diag_min:.4f}/{class_diag_mean:.4f}/{class_diag_max:.4f}",
                flush=True,
            )
            # The ACTUAL track classifier's behavior -- everything labeled
            # "objectness" above is box_head's frozen output, not this head.
            tc = getattr(criterion, "last_track_class_stats", None)
            if tc is not None:
                print(
                    f"    [diag] track_class predictions (last local video): "
                    f"n={tc['n']}  acc {tc['accuracy']:.4f}  "
                    f"p(mean) {tc['prob_mean']:.4f}  "
                    f"p(accepted) {tc['prob_pos_mean']:.4f}  "
                    f"p(rejected) {tc['prob_neg_mean']:.4f}  "
                    f"target_pos_frac {tc['frac_positive_target']:.4f}",
                    flush=True,
                )
            oq = last_output_queries_stats
            print(
                f"    [diag] output_queries (query_head.norm's output) "
                f"norm {oq.get('norm', float('nan')):.4f}  "
                f"std {oq.get('std', float('nan')):.6f}  "
                f"has_nan {oq.get('has_nan')}  has_inf {oq.get('has_inf')}",
                flush=True,
            )
            shared_norm = oq.get("shared_norm", float("nan"))
            per_query_norm = oq.get("per_query_deviation_norm", float("nan"))
            ratio = shared_norm / per_query_norm if per_query_norm else float("nan")
            print(
                f"    [diag] output_queries decomposition: shared(mean-across-queries) "
                f"norm {shared_norm:.4f}  per_query_deviation norm(mean) {per_query_norm:.4f}  "
                f"shared/per_query ratio {ratio:.2f}x",
                flush=True,
            )
            print(
                f"    [diag] query_updater bias_norm {query_updater_bias_norm:.4f}  "
                f"weight_norm {query_updater_weight_norm:.4f}  "
                f"q (Q^lrn) weight_norm {q_lrn_norm:.4f}",
                flush=True,
            )
            mq = last_match_quality
            if "num_matched" in mq:
                print(
                    f"    [diag] matcher quality (last local video): num_matched {mq['num_matched']}  "
                    f"IoU(min/mean/max) {mq['iou_min']:.4f}/{mq['iou_mean']:.4f}/{mq['iou_max']:.4f}  "
                    f"objectness(mean) {mq['matched_class_score_mean']:.4f}",
                    flush=True,
                )
            elif mq:
                print("    [diag] matcher quality (last local video): no GT tracks in this clip", flush=True)
            if mq:
                # UNMATCHED query classifier score -- see _matcher_quality_stats'
                # docstring for why this matters: a high score here (or a
                # large unmatched_frac_above_keep_threshold) means eval-time
                # inference (which scores/keeps every query independently, no
                # matcher involved) is likely flooding results with
                # false-positive detections regardless of how good the
                # matched queries look.
                print(
                    f"    [diag] UNMATCHED queries (n={mq['num_unmatched']}): "
                    f"objectness mean {mq['unmatched_class_score_mean']:.4f}  "
                    f"max {mq['unmatched_class_score_max']:.4f}  "
                    f"frac > keep_threshold({CONFIG.eval.keep_threshold}) "
                    f"{mq['unmatched_frac_above_keep_threshold']:.4f}",
                    flush=True,
                )
            if rolling_iou:
                # Rolling MEAN over the last len(rolling_iou) matched videos
                # (up to ROLLING_WINDOW) -- smooths over the noise in any
                # single logged snapshot above (often just 1-2 matched
                # queries per video), so a claim like "IoU is trending down"
                # can be checked against many more matched-query observations
                # than a handful of chat-pasted log lines.
                print(
                    f"    [diag] rolling matched-query stats (last {len(rolling_iou)} matched videos): "
                    f"IoU(mean) {sum(rolling_iou) / len(rolling_iou):.4f}",
                    flush=True,
                )

        if is_main and checkpoint_every and step > 0 and step % checkpoint_every == 0:
            _save_checkpoint(raw_model, optimizer, scheduler, step, output_dir)

        if eval_every and test_root_path and step > 0 and step % eval_every == 0:
            if is_main:
                _run_periodic_eval(raw_model, test_root_path, step, num_frames, image_resolution, patch_size, device)
            _barrier()

        step += 1

    if is_main:
        _save_checkpoint(raw_model, optimizer, scheduler, step, output_dir)
        if test_root_path:
            _run_periodic_eval(raw_model, test_root_path, step, num_frames, image_resolution, patch_size, device)
    _barrier()

    if world_size > 1:
        dist.destroy_process_group()


class _null_context:
    def __enter__(self):
        return None

    def __exit__(self, *exc_info):
        return False


def _barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _infinite(dataloader: torch.utils.data.DataLoader, sampler: DistributedSampler | None):
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dataloader:
            yield batch[0]
        epoch += 1


def _run_periodic_eval(
    model: QueryTracker,
    test_root_path: str,
    step: int,
    num_frames: int,
    image_resolution: int,
    patch_size: int,
    device: torch.device,
) -> None:
    """Runs a full eval pass over test_root_path ONLY (never train_root_path)
    using the model's current in-memory weights, then restores train mode so
    the training loop can resume immediately after. QueryTracker.train()
    keeps the frozen aggregator pinned to eval mode regardless -- see its
    docstring -- so this is safe to call mid-training."""
    metrics = run_evaluation(
        model, test_root_path, num_frames=num_frames, image_resolution=image_resolution,
        patch_size=patch_size, device=device,
    )
    model.train()
    metrics_str = "  ".join(f"{name} {value:.4f}" for name, value in metrics.items())
    print(f"[eval @ iter {step}] {metrics_str}", flush=True)


def _trainable_model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """model.state_dict() with aggregator.* dropped -- it's FROZEN
    (requires_grad=False, see query_tracker.py's QueryTracker.__init__) and
    always reloadable from the original VGGT-Omega checkpoint
    (vggt_checkpoint_path), so saving it into every training checkpoint is
    pure waste: the aggregator alone is a ~1B-parameter model. Loading
    tolerates the resulting missing keys already (see
    _load_compatible_model_state's allowed_obsolete_prefixes)."""
    return {
        key: value for key, value in model.state_dict().items()
        if not key.startswith(_FROZEN_SUBMODULE_PREFIXES)
    }


def _save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"query_tracker_step{step}.pt")
    torch.save(
        {
            "step": step,
            "model": _trainable_model_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        path,
    )
    print(f"Saved checkpoint: {path}", flush=True)


def _load_compatible_model_state(
    model: torch.nn.Module,
    checkpoint: dict,
    checkpoint_path: str,
    extra_allowed_missing_prefixes: tuple[str, ...] = (),
) -> None:
    """`aggregator.*` is allowed to be MISSING -- _save_checkpoint
    deliberately excludes it (see _trainable_model_state) since it's frozen
    and always reloadable from the original VGGT-Omega checkpoint, loaded
    separately inside QueryTracker.__init__ itself, BEFORE this function
    ever runs. Any OTHER missing/unexpected key still fails loudly -- in
    particular, a checkpoint saved by the pre-box-regression (mask-based)
    architecture is NOT loadable here (mask_head/upscale/depth_fusion keys
    have no counterpart in this model at all, and box_head has no
    counterpart in an old checkpoint) -- this is a genuine architecture
    change, not a warm-startable transition; a real error here pointing at
    those key names means "wrong checkpoint for this architecture", not a
    bug in this loading logic.

    extra_allowed_missing_prefixes: additional prefixes allowed to be
    MISSING on top of the always-allowed ones above -- e.g.
    _load_finetune_checkpoint's discard_class_head passes
    ("track_class_head.",) here, since it deliberately strips those
    keys from checkpoint["model"] before this function ever sees them."""
    if "model" not in checkpoint:
        raise ValueError(f"{checkpoint_path} has no 'model' state")

    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    allowed_obsolete_prefixes = _FROZEN_SUBMODULE_PREFIXES + extra_allowed_missing_prefixes
    missing = [
        key for key in incompatible.missing_keys
        if not key.startswith(allowed_obsolete_prefixes)
    ]
    unexpected = [
        key for key in incompatible.unexpected_keys
        if not key.startswith(allowed_obsolete_prefixes)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is incompatible with the current model. "
            f"Missing keys: {missing}; unexpected keys: {unexpected}"
        )


def _load_finetune_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str,
    device: torch.device,
    verbose: bool = True,
    discard_class_head: bool = False,
) -> None:
    """Load model weights only; optimizer, scheduler, and step stay fresh.

    discard_class_head=True drops every "track_class_head." key from the
    checkpoint's state dict BEFORE loading, so the head falls back to
    TrackClassHead's fresh random init while every other submodule --
    box_head/blocks/q/query_updater/projection -- still warm-starts
    normally. Use it when a previously-trained track class head learned its
    decision boundary from a mismatched source distribution and that
    inherited boundary is a bias to unlearn rather than a useful prior.

    OBSOLETE PER-FRAME class_head IS ALWAYS DROPPED
    -------------------------------------------------------------------
    A checkpoint saved BEFORE the per-frame class_head was removed (see
    query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY") contains
    `query_head.class_head.*` keys that have no counterpart in this model
    at all, and contains NO `track_class_head.*` keys. Both conditions
    would otherwise make _load_compatible_model_state fail loudly as an
    architecture mismatch.

    That is the correct default for a genuine architecture change -- but
    this ONE transition is deliberately warm-startable, because the entire
    box branch (which is what phase 2 freezes and builds on) is unchanged
    by the class-head redesign. The obsolete keys are therefore dropped
    unconditionally here, and the brand-new track_class_head is always
    allowed to be missing (it trains from scratch in phase 2 by design)."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint = dict(checkpoint)

    # Always drop the obsolete per-frame class_head (see docstring above).
    obsolete = [k for k in checkpoint["model"] if k.startswith("query_head.class_head.")]
    if obsolete:
        checkpoint["model"] = {
            k: v for k, v in checkpoint["model"].items() if k not in obsolete
        }
        if verbose:
            print(
                f"Dropped {len(obsolete)} obsolete query_head.class_head.* key(s) from "
                f"{checkpoint_path} -- the per-frame classifier was replaced by "
                f"track_class_head (see query_head.py's \"OBJECTNESS, NOT "
                f"RECONSTRUCTABILITY\"). The box branch warm-starts normally.",
                flush=True,
            )

    if discard_class_head:
        discarded = [k for k in checkpoint["model"] if k.startswith("track_class_head.")]
        checkpoint["model"] = {
            k: v for k, v in checkpoint["model"].items() if k not in discarded
        }
        if verbose:
            print(
                f"discard_class_head: dropped {len(discarded)} track_class_head.* key(s) "
                f"from the checkpoint -- it will use its fresh random init instead.",
                flush=True,
            )

    # track_class_head is ALWAYS allowed to be missing: a pre-redesign
    # checkpoint has no such keys, and phase 2 trains it from scratch
    # anyway, so a missing head here is the expected case rather than a
    # corrupted-checkpoint signal.
    _load_compatible_model_state(
        model, checkpoint, checkpoint_path,
        extra_allowed_missing_prefixes=("track_class_head.",),
    )
    if verbose:
        print(
            f"Fine-tune warm start from {checkpoint_path} "
            f"(source_step={checkpoint.get('step', '?')}): model weights restored; "
            "optimizer/scheduler/step reset.",
            flush=True,
        )


def _load_training_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    checkpoint_path: str,
    device: torch.device,
    verbose: bool = True,
) -> int:
    """Restore a training checkpoint and return the next optimizer-step index.

    If optimizer parameter structure changed (e.g. a different freeze
    configuration than the checkpoint was saved under), model weights and
    scheduler position are still restored while optimizer moments start
    fresh.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    _load_compatible_model_state(model, checkpoint, checkpoint_path)

    optimizer_restored = False
    if "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
            optimizer_restored = True
        except ValueError as exc:
            if verbose:
                warnings.warn(
                    f"Could not restore optimizer moments ({exc}); continuing with a fresh "
                    "optimizer while preserving model weights and scheduler position.",
                    stacklevel=2,
                )

    scheduler_restored = False
    if "scheduler" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler"])
            scheduler_restored = True
            # A fresh optimizer does not receive checkpoint LRs through
            # scheduler.load_state_dict, so copy the restored scheduler's
            # current values into its parameter groups explicitly.
            if not optimizer_restored:
                for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
                    group["lr"] = lr
        except (ValueError, KeyError) as exc:
            if verbose:
                warnings.warn(
                    f"Could not restore scheduler state ({exc}); LR schedule restarts.",
                    stacklevel=2,
                )

    checkpoint_step = int(checkpoint.get("step", -1))
    next_step = checkpoint_step + 1
    if next_step < 0:
        raise ValueError(f"{checkpoint_path} has no valid non-negative training step")

    if verbose:
        print(
            f"Resumed checkpoint {checkpoint_path}: next_iter={next_step}, "
            f"optimizer_restored={optimizer_restored}, "
            f"scheduler_restored={scheduler_restored}",
            flush=True,
        )
    return next_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train QueryTracker on a YTVIS-style dataset.")
    parser.add_argument("--train-root-path", default=CONFIG.train.train_root_path,
        help="Dataset root for the TRAIN split (see query_tracker.py's docstring for layout).")
    parser.add_argument("--test-root-path", default=CONFIG.train.test_root_path,
        help="Dataset root for the TEST split, same layout as --train-root-path. Periodic eval "
             "(see --eval-every) always runs against this, never the train split. Leave empty to "
             "disable periodic eval.")
    parser.add_argument("--vggt-checkpoint-path", default=CONFIG.train.vggt_checkpoint_path,
        help="Path to a full VGGT-Omega checkpoint (for the frozen aggregator).")
    parser.add_argument("--videomt-checkpoint-path", default=CONFIG.train.videomt_checkpoint_path,
        help="Optional path to a trimmed VidEoMT checkpoint to warm-start QueryHead. Leave empty "
             "to train QueryHead from random init.")
    parser.add_argument("--resume-checkpoint", default=None,
        help="Resume model/optimizer/scheduler/step from a checkpoint saved by train.py. "
             "Supersedes --videomt-checkpoint-path.")
    parser.add_argument("--finetune-checkpoint", default=None,
        help="Load model weights from a train.py checkpoint, but start a fresh optimizer, "
             "scheduler, and step counter using --finetune-iters/--finetune-lr. Mutually "
             "exclusive with --resume-checkpoint and supersedes --videomt-checkpoint-path.")
    parser.add_argument("--output-dir", default="./query_tracker_out")
    parser.add_argument("--effective-batch-size", type=int, default=CONFIG.train.effective_batch_size)
    parser.add_argument("--max-iters", type=int, default=CONFIG.train.max_iters)
    parser.add_argument("--finetune-iters", type=int, default=CONFIG.train.finetune_iters,
        help="Number of optimizer steps in --finetune-checkpoint mode.")
    parser.add_argument("--finetune-lr", type=float, default=CONFIG.optim.finetune_lr,
        help="Peak LR for the fresh optimizer/schedule in --finetune-checkpoint mode.")
    parser.add_argument("--freeze-box-branch", action="store_true",
        help="PHASE 2: freeze the entire box branch (q/query_updater/blocks/projection/"
             "box_head), leaving only track_class_head trainable, and switch the loss set to "
             "[\"track_class\"] alone. For training the clip-level reconstructability head on "
             "top of an already-converged box branch (see track_class_head.py). Typically "
             "combined with --finetune-checkpoint. Without this flag, training runs PHASE 1 "
             "(box regression + per-frame objectness).")
    parser.add_argument("--discard-class-head", action="store_true",
        help="Drop track_class_head's warm-started weights from --finetune-checkpoint so it "
             "starts from fresh random init, while every other submodule still warm-starts "
             "normally. Only meaningful when the checkpoint ALREADY contains a trained "
             "track_class_head whose decision boundary you want to discard -- a pre-redesign "
             "checkpoint has no such keys, so this is a no-op for it. Requires "
             "--finetune-checkpoint.")
    parser.add_argument("--num-frames", type=int, default=CONFIG.data.num_frames)
    parser.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    parser.add_argument("--patch-size", type=int, default=CONFIG.model.patch_size)
    parser.add_argument("--device", default=CONFIG.train.device)
    parser.add_argument("--log-every", type=int, default=CONFIG.train.log_every)
    parser.add_argument("--checkpoint-every", type=int, default=CONFIG.train.checkpoint_every)
    parser.add_argument("--eval-every", type=int, default=CONFIG.train.eval_every,
        help="Run a full eval pass over --test-root-path every this many iterations. 0 disables "
             "periodic eval (only a final eval still runs after training, if --test-root-path is set).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train(
        train_root_path=args.train_root_path,
        test_root_path=args.test_root_path,
        vggt_checkpoint_path=args.vggt_checkpoint_path,
        videomt_checkpoint_path=args.videomt_checkpoint_path,
        output_dir=args.output_dir,
        effective_batch_size=args.effective_batch_size,
        max_iters=args.max_iters,
        num_frames=args.num_frames,
        image_resolution=args.image_resolution,
        patch_size=args.patch_size,
        device=args.device,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        eval_every=args.eval_every,
        resume_checkpoint=args.resume_checkpoint,
        finetune_checkpoint=args.finetune_checkpoint,
        finetune_iters=args.finetune_iters,
        finetune_lr=args.finetune_lr,
        freeze_box_branch=args.freeze_box_branch,
        discard_class_head=args.discard_class_head,
    )


if __name__ == "__main__":
    main()

