"""
Training loop for QueryTracker: frozen VGGT-Omega aggregator + QueryHead,
trained with VideoSetCriterion (mask BCE + mask dice for matched queries,
plus an empty-mask BCE for unmatched queries -- no classification loss, no
class_head, see query_head.py's and criterion.py's module docstrings),
matched via ConsistentHungarianMatcher, and the AdamW + two-stage
warmup-poly schedule from query_tracker/optim.py.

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
loss_mask/loss_dice, `num_empty_masks` (total unmatched-query count) for
loss_empty_mask -- *inside* the loss, before backward(). If each video's
backward() call uses its own LOCAL normalizer, summing gradients across an
accumulation window computes sum(loss_i / norm_i), NOT sum(loss_i) /
sum(norm_i) -- these differ whenever norm_i varies across videos in the
window (e.g. one video with 1 track, another with 8), and only the latter
matches what a true batched loss would produce.

Fix: a two-pass accumulation window. Pass 1 peeks at every video's `masks`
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
from collections import deque

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from query_tracker.config import CONFIG
from query_tracker.criterion import VideoSetCriterion, downsample_masks
from query_tracker.consistent_matcher import ConsistentHungarianMatcher
from query_tracker.eval import run_evaluation
from query_tracker.optim import build_optimizer, build_scheduler
from query_tracker.postprocess import mask_confidence_scores
from query_tracker.query_tracker import QueryTracker
from query_tracker.ytvis_dataloader import YTVISDataset, collate_fn


def _to_device(sample: dict, device: torch.device) -> dict:
    return {
        **sample,
        "image": sample["image"].to(device),
        "masks": sample["masks"].to(device),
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
    dist.init_process_group(backend=backend)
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


def _mask_anneal_prob(start_iter: int, current_iter: int, end_iter: int, poly_power: float) -> float:
    """One block's P_mask at `current_iter`: 1.0 before start_iter, 0.0 at/
    after end_iter, polynomial decay in between -- matches VidEoMT's
    AttentionMaskAnnealingHook.mask_annealing exactly (see the mask-annealing
    design notes in memory)."""
    if current_iter < start_iter:
        return 1.0
    if current_iter >= end_iter:
        return 0.0
    progress = (current_iter - start_iter) / (end_iter - start_iter)
    return (1.0 - progress) ** poly_power


@torch.no_grad()
def _matcher_quality_stats(matcher: torch.nn.Module, outputs: dict, targets: list[dict]) -> dict:
    """Runs the SAME matcher call criterion.forward makes internally (cheap,
    @torch.no_grad(), no side effects) purely for diagnostics: how good are
    the query<->GT assignments the matcher is actually producing (mask cost/
    dice cost only, see consistent_matcher.py -- no classification cost,
    this model has no class_head)? Also reports each matched query's own
    mask_confidence_scores value (see postprocess.py) -- the mask-quality
    signal that now drives keep/discard at inference, in place of a
    classifier -- so a poor confidence score on a genuinely well-matched
    (high-IoU) query is directly visible as a training-health signal, the
    same role class_head's real_class_prob used to play before it was
    removed entirely (see criterion.py's module docstring for that history).

    ALSO reports mask_confidence_scores for the UNMATCHED queries (every
    query NOT assigned a GT track this clip -- the vast majority, ~198-199
    of 200). These queries get NO mask-loss gradient (loss_masks only
    supervises matched queries), so nothing ever explicitly trains them
    toward "predict nothing here" -- unlike the old class_head design, where
    an unmatched query was explicitly labeled no-object and trained toward
    it. If mask_head's weights generalize a "sharp, confident-looking mask"
    STYLE from training on matched queries, an unmatched query could produce
    a confident (by mask_confidence_scores' definition -- internally
    consistent thresholded region) but MEANINGLESS mask, since nothing
    constrains WHERE that confidence points for a query that was never a
    real target. At inference (postprocess.py), every one of the 200 queries
    is scored and kept independently, with NO matcher involved at all -- if
    unmatched queries are commonly high-confidence, this would flood eval
    with false-positive detections and could fully explain AP=0.000 despite
    excellent matched-query IoU/confidence during training. See the
    class-collapse investigation in memory.

    Returns {} if the clip has zero GT tracks (nothing to match).
    """
    mask_h, mask_w = outputs["mask_logits"].shape[-2:]
    ds_targets = [
        {"masks": downsample_masks(t["masks"], (mask_h, mask_w))} for t in targets
    ]
    indices = matcher(outputs, ds_targets)
    pred_idx, gt_idx = indices[0]

    all_mask_logits = outputs["mask_logits"][0]  # (T, num_queries, H, W)
    num_queries = all_mask_logits.shape[1]
    all_confidence = mask_confidence_scores(all_mask_logits, mask_threshold=0.5)  # (num_queries,)

    unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=all_confidence.device)
    if pred_idx.numel() > 0:
        unmatched_mask[pred_idx] = False
    unmatched_confidence = all_confidence[unmatched_mask]  # (num_queries - num_matched,)

    stats = {
        "num_unmatched": int(unmatched_mask.sum()),
        "unmatched_mask_confidence_mean": unmatched_confidence.mean().item() if unmatched_confidence.numel() else float("nan"),
        "unmatched_mask_confidence_max": unmatched_confidence.max().item() if unmatched_confidence.numel() else float("nan"),
        "unmatched_frac_above_keep_threshold": (
            (unmatched_confidence > CONFIG.eval.keep_threshold).float().mean().item()
            if unmatched_confidence.numel() else float("nan")
        ),
    }

    if pred_idx.numel() == 0:
        return stats

    pred_mask_logits = all_mask_logits[:, pred_idx]  # (T, num_matched, H, W)
    pred_masks = pred_mask_logits.sigmoid() > 0.5
    gt_masks = ds_targets[0]["masks"][gt_idx].to(pred_masks.device).bool()  # (num_matched, T, H, W)
    gt_masks = gt_masks.transpose(0, 1)  # (T, num_matched, H, W)

    intersection = (pred_masks & gt_masks).sum(dim=(0, 2, 3)).float()  # (num_matched,)
    union = (pred_masks | gt_masks).sum(dim=(0, 2, 3)).float()
    iou = torch.where(union > 0, intersection / union, torch.zeros_like(union))

    confidence = mask_confidence_scores(pred_mask_logits, mask_threshold=0.5)  # (num_matched,)

    stats.update({
        "num_matched": int(pred_idx.numel()),
        "iou_min": iou.min().item(),
        "iou_mean": iou.mean().item(),
        "iou_max": iou.max().item(),
        "matched_mask_confidence_mean": confidence.mean().item(),
    })
    return stats


def _mask_anneal_probs(step: int) -> list[float] | None:
    """Per-block P_mask list at this training step, or None if mask
    annealing is disabled (CONFIG.mask_annealing.enabled=False) -- see
    query_head.py's run_l2_blocks (attn_mask_probs=None skips masking
    entirely, including the extra per-block mask-head forward passes)."""
    if not CONFIG.mask_annealing.enabled:
        return None
    return [
        _mask_anneal_prob(start, step, end, CONFIG.mask_annealing.poly_power)
        for start, end in zip(CONFIG.mask_annealing.start_iters, CONFIG.mask_annealing.end_iters)
    ]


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
) -> None:
    device = torch.device(device)
    rank, local_rank, world_size = _setup_distributed(device)
    is_main = rank == 0
    if device.type == "cuda" and world_size > 1:
        device = torch.device("cuda", local_rank)

    raw_model = QueryTracker(
        checkpoint_path=vggt_checkpoint_path,
        patch_size=patch_size,
        query_head_checkpoint_path=videomt_checkpoint_path or None,
    ).to(device)

    model = raw_model
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = DistributedDataParallel(
            raw_model, find_unused_parameters=False, **ddp_kwargs
        )

    # Mask annealing's deep supervision produces one aux_outputs entry per L2
    # block EXCLUDING the final one (l2_depth - 1) whenever it's enabled --
    # see query_head.py's run_l2_blocks/forward. VideoSetCriterion needs this
    # count upfront to build its default weight_dict (CONFIG.criterion.
    # aux_loss_weight applied to every aux layer's loss terms).
    num_aux_layers = (CONFIG.model.l2_depth - 1) if CONFIG.mask_annealing.enabled else 0
    matcher = ConsistentHungarianMatcher()
    criterion = VideoSetCriterion(matcher=matcher, num_aux_layers=num_aux_layers).to(device)

    # Captures output_queries (query_head.norm's output -- see query_head.py's
    # run_l2_blocks, where self.norm is applied once per L2 block, so within
    # one frame's forward pass the LAST call is the final block's, i.e. the
    # frame's output_queries) for diagnostics -- kept from the class-collapse
    # investigation (see criterion.py's module docstring) as a general
    # representation-health check: a degenerate/collapsed output_queries
    # (e.g. every query converging to the same vector) would show up here
    # as a large shared/per-query-deviation ratio, independent of whatever
    # currently consumes output_queries downstream (today: mask_head only,
    # no class_head).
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

    optimizer = build_optimizer(raw_model)
    scheduler = build_scheduler(optimizer, max_iters=max_iters)

    # effective_batch_size is GLOBAL (total videos per optimizer.step across
    # all ranks); each rank accumulates its own share, see _split_window_size.
    local_window_size = _split_window_size(effective_batch_size, world_size, rank)

    data_iter = _infinite(dataloader, sampler)
    step = 0
    train_start = time.perf_counter()

    # Rolling window of matched-query IoU/mask_confidence readings, ACROSS
    # steps (not just the single last-local-video snapshot _matcher_quality_
    # stats reports each log_every steps) -- individual snapshots are noisy
    # (often only 1-2 matched queries per logged video, see
    # _matcher_quality_stats), so a trend claim based on a handful of chat-
    # pasted log lines can be misleading. This smooths over ROLLING_WINDOW
    # matched videos (not steps -- "no GT tracks in this clip" logs don't
    # push anything into the deque) so the printed rolling mean reflects
    # many more matched-query observations than a single [diag] line does.
    ROLLING_WINDOW = 200
    rolling_iou = deque(maxlen=ROLLING_WINDOW)
    rolling_mask_confidence = deque(maxlen=ROLLING_WINDOW)

    while step < max_iters:
        local_window = [_to_device(next(data_iter), device) for _ in range(local_window_size)]

        # Pass 1: window-wide num_masks/num_empty_masks normalizers.
        # Computed locally with no model forward, then all-reduced across
        # ranks so every rank normalizes against the SAME global total --
        # see module docstring for why this must span ranks, not just each
        # rank's local videos.
        local_num_masks = sum(sample["masks"].shape[0] for sample in local_window)
        local_num_empty_masks = criterion.num_empty_masks_for(
            num_queries=raw_model.query_head.num_queries,
            targets=[{"masks": sample["masks"]} for sample in local_window],
        )
        window_num_masks = max(_all_reduce_sum(local_num_masks, device), 1)
        window_num_empty_masks = max(_all_reduce_sum(local_num_empty_masks, device), 1)

        optimizer.zero_grad(set_to_none=True)
        window_losses = {k: 0.0 for k in criterion.weight_dict}
        last_mask_logits = None
        last_match_quality = {}

        # Per-block P_mask for EoMT-style masked attention/deep supervision,
        # fixed for this whole optimizer step (recomputed only once per
        # step, not per video in the window) -- see mask-annealing design
        # notes in memory and _mask_anneal_probs above.
        attn_mask_probs = _mask_anneal_probs(step)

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
                outputs = model(sample["image"], patch_h, patch_w, attn_mask_probs=attn_mask_probs)
                last_mask_logits = outputs["mask_logits"].detach()
                targets = [{"masks": sample["masks"]}]

                if is_last_in_window:
                    last_match_quality = _matcher_quality_stats(matcher, outputs, targets)
                    if "iou_mean" in last_match_quality:
                        rolling_iou.append(last_match_quality["iou_mean"])
                        rolling_mask_confidence.append(last_match_quality["matched_mask_confidence_mean"])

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

        # mask_head diagnostics, captured BEFORE optimizer.step() (which would
        # otherwise update the weights out from under this snapshot). No
        # class_head anymore (see criterion.py's module docstring) -- these
        # track mask_head (the sole remaining prediction head) instead, for
        # the same "is training actually progressing" visibility class_head's
        # diagnostics used to provide.
        mask_head_weight_norm = sum(
            p.detach().norm().item() ** 2 for p in raw_model.query_head.mask_head.parameters()
        ) ** 0.5
        mask_head_grad_norm = sum(
            p.grad.detach().norm().item() ** 2
            for p in raw_model.query_head.mask_head.parameters()
            if p.grad is not None
        ) ** 0.5
        # query_updater is a plain Linear applied to Q_{t-1} in fuse_queries
        # (Q_t^F = query_updater(Q_{t-1}) + Q^lrn) -- its bias is a candidate
        # source of a growing shared/DC component in output_queries: a
        # Linear layer's bias is EXACTLY a shared, input-independent additive
        # term, injected fresh every frame and compounding across a clip's T
        # frames. See the class-collapse investigation in memory.
        query_updater_bias_norm = raw_model.query_head.query_updater.bias.detach().norm().item()
        query_updater_weight_norm = raw_model.query_head.query_updater.weight.detach().norm().item()
        q_lrn_norm = raw_model.query_head.q.weight.detach().norm().item()
        if last_mask_logits is not None:
            # mask_confidence_scores expects (T, Q, H, W); last_mask_logits
            # is (B, T, Q, H, W) with B=1 in practice (see QueryTracker's
            # forward docstring).
            mask_confidences = mask_confidence_scores(last_mask_logits[0], mask_threshold=0.5)
            diag_min, diag_mean, diag_max = (
                mask_confidences.min().item(), mask_confidences.mean().item(), mask_confidences.max().item()
            )
        else:
            diag_min = diag_mean = diag_max = float("nan")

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
            per_iter = elapsed / (step + 1)
            eta = datetime.timedelta(seconds=int(per_iter * (max_iters - step - 1)))
            aux_loss_total = sum(v for k, v in window_losses.items() if "_aux_" in k)
            print(
                f"iter {step:6d}/{max_iters}  eta {eta}  "
                f"total_loss {total_loss:.4f}  "
                f"loss_mask {window_losses['loss_mask']:.4f}  "
                f"loss_dice {window_losses['loss_dice']:.4f}  "
                f"loss_empty_mask {window_losses['loss_empty_mask']:.4f}  "
                f"loss_empty_mask_peak {window_losses['loss_empty_mask_peak']:.4f}  "
                f"loss_aux_total {aux_loss_total:.4f}  "
                f"lr {lr:.3e}  "
                f"world_size {world_size}",
                flush=True,
            )
            if attn_mask_probs is not None:
                probs_str = "/".join(f"{p:.3f}" for p in attn_mask_probs)
                print(f"    [diag] mask_anneal P_mask per L2 block: [{probs_str}]", flush=True)
            print(
                f"    [diag] mask_head weight_norm {mask_head_weight_norm:.4f}  "
                f"grad_norm {mask_head_grad_norm:.6f}  "
                f"mask_confidence(min/mean/max on last local video) "
                f"{diag_min:.4f}/{diag_mean:.4f}/{diag_max:.4f}",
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
                    f"matched-query mask_confidence(mean) {mq['matched_mask_confidence_mean']:.4f}",
                    flush=True,
                )
            elif mq:
                print("    [diag] matcher quality (last local video): no GT tracks in this clip", flush=True)
            if mq:
                # UNMATCHED query mask confidence -- see _matcher_quality_stats'
                # docstring for why this matters: unmatched queries get no
                # mask-loss supervision at all, so a high score here (or a
                # large unmatched_frac_above_keep_threshold) means eval-time
                # inference (which scores/keeps all 200 queries independently,
                # no matcher involved) is likely flooding results with
                # false-positive detections regardless of how good the
                # matched queries look -- a strong candidate explanation for
                # AP staying at/near 0 despite excellent matched-query IoU.
                print(
                    f"    [diag] UNMATCHED queries (n={mq['num_unmatched']}): "
                    f"mask_confidence mean {mq['unmatched_mask_confidence_mean']:.4f}  "
                    f"max {mq['unmatched_mask_confidence_max']:.4f}  "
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
                    f"IoU(mean) {sum(rolling_iou) / len(rolling_iou):.4f}  "
                    f"mask_confidence(mean) {sum(rolling_mask_confidence) / len(rolling_mask_confidence):.4f}",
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
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        path,
    )
    print(f"Saved checkpoint: {path}", flush=True)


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
    parser.add_argument("--output-dir", default="./query_tracker_out")
    parser.add_argument("--effective-batch-size", type=int, default=CONFIG.train.effective_batch_size)
    parser.add_argument("--max-iters", type=int, default=CONFIG.train.max_iters)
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
    )


if __name__ == "__main__":
    main()

