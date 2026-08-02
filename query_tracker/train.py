"""
Training loop for QueryTracker: frozen VGGT-Omega aggregator + QueryHead,
trained with VideoSetCriterion (focal classification loss on LogitNorm'd
logits + mask BCE + mask dice, matched via ConsistentHungarianMatcher) and
the AdamW + two-stage warmup-poly schedule from query_tracker/optim.py.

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
loss_mask/loss_dice, `ce_normalizer` (total num_frames*num_queries elements,
see criterion.py's loss_labels docstring) for loss_ce -- *inside* the loss,
before backward(). If each video's backward() call uses its own LOCAL
normalizer, summing gradients across an accumulation window computes
sum(loss_i / norm_i), NOT sum(loss_i) / sum(norm_i) -- these differ whenever
norm_i varies across videos in the window (e.g. one video with 1 track,
another with 8), and only the latter matches what a true batched loss would
produce.

Fix: a two-pass accumulation window. Pass 1 peeks at every video's `labels`
tensor (already loaded by the dataloader -- no model forward needed) to
compute BOTH window-wide totals upfront (`num_masks` directly, `ce_normalizer`
via `VideoSetCriterion.ce_normalizer_for`, computable with no forward pass
since loss_ce's normalizer is a plain element count, independent of GT
content or predictions -- see that method's docstring: focal loss's
per-element weight depends on the model's OWN prediction, so unlike
eos_coef-weighted plain CE's class-weighted-sum normalizer, only a plain
count can be computed before any forward pass). Pass 2 runs one
forward+backward per video, passing those SAME fixed totals into
VideoSetCriterion.forward(..., num_masks=..., ce_normalizer=...) instead of
letting either default to each video's own count. This exactly reproduces
the gradient a true batched loss would produce, while still only ever
holding one video's forward-pass activations in memory at a time.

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
normalization trap that motivated `ce_normalizer_for`/`num_masks` sharing
applies again, one level up: `window_num_masks`/`window_ce_normalizer` must
be computed over the FULL global window (all ranks' videos combined, via
all-reduce), not just each rank's local slice -- otherwise DDP's gradient
all-reduce (a SUM across ranks) would combine gradients that were each
normalized against a different, rank-local total, which is the exact same
sum(loss_i/norm_i) != sum(loss_i)/sum(norm_i) bug in a different guise.

Gradients are only synced once per optimizer step (via `model.no_sync()`
for every backward() except the window's last), not once per video --
DDP's default is to all-reduce on every backward() call, which would be
correct but waste world_size-1 extra all-reduces per accumulation window.
"""

import argparse
import datetime
import os
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler

from query_tracker.config import CONFIG
from query_tracker.criterion import VideoSetCriterion, downsample_masks, logit_norm
from query_tracker.consistent_matcher import ConsistentHungarianMatcher
from query_tracker.eval import run_evaluation
from query_tracker.optim import build_optimizer, build_scheduler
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
def _matcher_quality_stats(
    matcher: torch.nn.Module, outputs: dict, targets: list[dict], logit_norm_temperature: float
) -> dict:
    """Runs the SAME matcher call criterion.forward makes internally (cheap,
    @torch.no_grad(), no side effects) purely for diagnostics: how good are
    the query<->GT assignments the matcher is actually producing? A
    class_head collapse driven by genuine class imbalance should still show
    GOOD matches (high IoU) on whichever query each GT track lands on -- the
    problem would be purely "predict no-object more often than not" pressure
    from the loss weighting. If matches are instead poor (low IoU, i.e. the
    matcher isn't even reliably picking a query that's actually painting the
    right pixels), then loss_ce is supervising class_head on effectively
    noisy/inconsistent targets from one video to the next, which would ALSO
    produce a real-vs-no-object collapse regardless of eos_coef -- a
    completely different root cause requiring a completely different fix
    (matcher costs / mask quality, not classification-loss weighting). See
    the class-collapse investigation in memory for why this needed
    isolating: cost_mask was found to be weighted 20.0 (matching VidEoMT,
    not our earlier guessed 1.0), so matching could plausibly be dominated
    by mask cost in a way that behaves very differently from what our
    earlier (wrongly-weighted) matcher-cost analysis assumed.

    Reports BOTH raw-logit and LogitNorm'd (i.e. what loss_ce is ACTUALLY
    trained on -- see criterion.py's loss_labels) real-class probability for
    the matched query. These can differ enormously: a full 60k-iteration run
    at logit_norm_temperature=0.04 showed raw probs around 0.19-0.24 (looked
    healthy) while the LogitNorm'd probs were 0.0000 for every query (fully
    saturated) -- the diagnostic previously only reported the raw version,
    which silently hid that loss_ce's actual training signal was saturated
    the entire run. Never trust raw-logit probabilities alone as a proxy for
    what the loss is training on when LogitNorm is active.

    Returns {} if the clip has zero GT tracks (nothing to match).
    """
    mask_h, mask_w = outputs["mask_logits"].shape[-2:]
    ds_targets = [
        {"labels": t["labels"], "masks": downsample_masks(t["masks"], (mask_h, mask_w))} for t in targets
    ]
    indices = matcher(outputs, ds_targets)
    pred_idx, gt_idx = indices[0]
    if pred_idx.numel() == 0:
        return {}

    pred_masks = (outputs["mask_logits"][0, :, pred_idx].sigmoid() > 0.5)  # (T, num_matched, H, W)
    gt_masks = ds_targets[0]["masks"][gt_idx].to(pred_masks.device).bool()  # (num_matched, T, H, W)
    gt_masks = gt_masks.transpose(0, 1)  # (T, num_matched, H, W)

    intersection = (pred_masks & gt_masks).sum(dim=(0, 2, 3)).float()  # (num_matched,)
    union = (pred_masks | gt_masks).sum(dim=(0, 2, 3)).float()
    iou = torch.where(union > 0, intersection / union, torch.zeros_like(union))

    matched_logits = outputs["class_logits"][0, :, pred_idx]  # (T, num_matched, C)
    raw_real_class_probs = matched_logits.softmax(dim=-1)[..., :-1]
    normed_real_class_probs = logit_norm(matched_logits.float(), logit_norm_temperature).softmax(dim=-1)[..., :-1]

    return {
        "num_matched": int(pred_idx.numel()),
        "iou_min": iou.min().item(),
        "iou_mean": iou.mean().item(),
        "iou_max": iou.max().item(),
        "matched_real_class_prob_mean": raw_real_class_probs.mean().item(),
        "matched_real_class_prob_normed_mean": normed_real_class_probs.mean().item(),
    }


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

    # Captures class_head's INPUT (output_queries) for diagnostics, without
    # changing QueryHead's return contract (which criterion.py/
    # consistent_matcher.py also consume) -- see the class-collapse
    # investigation this was added for: bias values alone didn't explain a
    # second collapse after fixing matcher.cost_class, so we need to see
    # whether the problem is upstream of class_head (e.g. output_queries
    # itself degenerate) rather than in class_head's own weights.
    last_output_queries_stats = {}

    def _capture_output_queries(module, args):
        output_queries = args[0].detach()  # (B, num_queries, query_dim)
        last_output_queries_stats["norm"] = output_queries.norm().item()
        last_output_queries_stats["std"] = output_queries.std().item()
        last_output_queries_stats["has_nan"] = bool(torch.isnan(output_queries).any())
        last_output_queries_stats["has_inf"] = bool(torch.isinf(output_queries).any())

        # Shared (across-query mean) vs per-query-diagnostic (deviation from
        # that mean) decomposition -- tests whether class_head could plausibly
        # be fitting a shortcut on the shared/DC component (e.g. inherited
        # from Q^lrn / self.q.weight, which is the SAME fixed embedding for
        # every training clip) rather than the genuinely per-query signal
        # that should drive real-class-vs-no-object decisions. A large,
        # growing shared_norm relative to per_query_deviation_norm supports
        # that theory. See the class-collapse investigation this was added for.
        shared_component = output_queries.mean(dim=1, keepdim=True)  # (B, 1, query_dim)
        per_query_deviation = output_queries - shared_component
        last_output_queries_stats["shared_norm"] = shared_component.norm().item()
        last_output_queries_stats["per_query_deviation_norm"] = per_query_deviation.norm(dim=-1).mean().item()

    raw_model.query_head.class_head.register_forward_pre_hook(_capture_output_queries)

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
    while step < max_iters:
        local_window = [_to_device(next(data_iter), device) for _ in range(local_window_size)]

        # Pass 1: window-wide loss normalizers. Computed locally with no
        # model forward, then all-reduced across ranks so every rank
        # normalizes against the SAME global total -- see module docstring
        # for why this must span ranks, not just this rank's local videos.
        local_targets = [{"labels": sample["labels"]} for sample in local_window]
        local_num_masks = sum(len(t["labels"]) for t in local_targets)
        local_ce_normalizer = criterion.ce_normalizer_for(
            num_frames=num_frames, num_queries=raw_model.query_head.num_queries, targets=local_targets
        )
        window_num_masks = max(_all_reduce_sum(local_num_masks, device), 1)
        window_ce_normalizer = _all_reduce_sum(local_ce_normalizer, device)

        optimizer.zero_grad(set_to_none=True)
        window_losses = {k: 0.0 for k in criterion.weight_dict}
        last_class_logits = None
        last_match_quality = {}

        # Per-block P_mask for EoMT-style masked attention/deep supervision,
        # fixed for this whole optimizer step (recomputed only once per
        # step, not per video in the window) -- see mask-annealing design
        # notes in memory and _mask_anneal_probs above.
        attn_mask_probs = _mask_anneal_probs(step)

        # Pass 2: one forward+backward per LOCAL video, sharing the
        # GLOBAL normalizers. DDP syncs gradients (all-reduce) automatically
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
                last_class_logits = outputs["class_logits"].detach()
                targets = [{"labels": sample["labels"], "masks": sample["masks"]}]

                if is_last_in_window:
                    last_match_quality = _matcher_quality_stats(
                        matcher, outputs, targets, criterion.logit_norm_temperature
                    )

                losses = criterion(
                    outputs, targets, num_masks=window_num_masks, ce_normalizer=window_ce_normalizer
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

        # class_head diagnostics, captured BEFORE optimizer.step() (which would
        # otherwise update the weights out from under this snapshot) -- added
        # to distinguish "class_head's gradient is genuinely near-zero /
        # something is broken in its training signal" from "loss_ce's value is
        # just small and rounds to 0.0000 in the log at 4 decimal places".
        # See the class-collapse investigation this was added for.
        class_head_weight_norm = raw_model.query_head.class_head.weight.detach().norm().item()
        class_head_grad_norm = (
            raw_model.query_head.class_head.weight.grad.detach().norm().item()
            if raw_model.query_head.class_head.weight.grad is not None
            else float("nan")
        )
        # Bias values directly (not just norm): a Linear layer collapsing to
        # "always predict no-object" for every query, regardless of input,
        # shows up as the bias term alone driving the decision -- bias gets
        # gradient contribution from every example regardless of features, so
        # it saturates fastest under severe, consistent class imbalance. Class
        # index order matches CriterionConfig.num_classes + 1: real class(es)
        # first, no-object last.
        class_head_bias = raw_model.query_head.class_head.bias.detach().tolist()
        # query_updater is a plain Linear applied to Q_{t-1} in fuse_queries
        # (Q_t^F = query_updater(Q_{t-1}) + Q^lrn) -- its bias is a candidate
        # source of the growing shared/DC component in output_queries: a
        # Linear layer's bias is EXACTLY a shared, input-independent additive
        # term, injected fresh every frame and compounding across a clip's T
        # frames. See the class-collapse investigation this was added for.
        query_updater_bias_norm = raw_model.query_head.query_updater.bias.detach().norm().item()
        query_updater_weight_norm = raw_model.query_head.query_updater.weight.detach().norm().item()
        q_lrn_norm = raw_model.query_head.q.weight.detach().norm().item()
        if last_class_logits is not None:
            # RAW-logit softmax probs -- NOT what loss_ce is actually trained
            # on when LogitNorm is active (see criterion.py's loss_labels).
            # Reported alongside the LogitNorm'd version below specifically
            # because a full 60k-iteration run at logit_norm_temperature=0.04
            # showed these raw probs looking healthy (0.19-0.24) while the
            # LogitNorm'd probs the loss actually trained on were 0.0000 for
            # every query the entire run -- see the class-collapse
            # investigation in memory. Never read this line alone as "is
            # training healthy" when LogitNorm is on.
            real_class_probs = last_class_logits.softmax(dim=-1)[..., :-1]
            diag_min, diag_mean, diag_max = (
                real_class_probs.min().item(), real_class_probs.mean().item(), real_class_probs.max().item()
            )
            normed_logits = logit_norm(last_class_logits.float(), criterion.logit_norm_temperature)
            normed_real_class_probs = normed_logits.softmax(dim=-1)[..., :-1]
            diag_normed_min, diag_normed_mean, diag_normed_max = (
                normed_real_class_probs.min().item(),
                normed_real_class_probs.mean().item(),
                normed_real_class_probs.max().item(),
            )
            # RAW (pre-softmax, pre-LogitNorm) logits for the first 10 queries,
            # last frame of the last local video processed this step -- shows
            # the actual numbers driving collapse instead of only softmax'd
            # summary stats, e.g. distinguishes "all logits uniformly very
            # negative" (supports a shared/non-diverse output_queries
            # component dominating class_head's weight) from "one enormous
            # outlier logit skewing softmax" or other patterns summary stats
            # hide.
            raw_logits_sample = last_class_logits[0, -1, :10].tolist()
        else:
            diag_min = diag_mean = diag_max = float("nan")
            diag_normed_min = diag_normed_mean = diag_normed_max = float("nan")
            raw_logits_sample = []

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
                f"loss_ce {window_losses['loss_ce']:.4f}  "
                f"loss_mask {window_losses['loss_mask']:.4f}  "
                f"loss_dice {window_losses['loss_dice']:.4f}  "
                f"loss_aux_total {aux_loss_total:.4f}  "
                f"lr {lr:.3e}  "
                f"world_size {world_size}",
                flush=True,
            )
            if attn_mask_probs is not None:
                probs_str = "/".join(f"{p:.3f}" for p in attn_mask_probs)
                print(f"    [diag] mask_anneal P_mask per L2 block: [{probs_str}]", flush=True)
            bias_str = "/".join(f"{b:.4f}" for b in class_head_bias)
            print(
                f"    [diag] class_head weight_norm {class_head_weight_norm:.4f}  "
                f"grad_norm {class_head_grad_norm:.6f}  "
                f"bias(real.../no-object) [{bias_str}]  "
                f"raw real_class_prob(min/mean/max) "
                f"{diag_min:.4f}/{diag_mean:.4f}/{diag_max:.4f}",
                flush=True,
            )
            # LogitNorm'd real_class_prob -- what loss_ce is ACTUALLY trained
            # on (see criterion.py's loss_labels). Can differ enormously from
            # the raw-logit line above; see that line's comment above for why
            # both are printed.
            print(
                f"    [diag] LogitNorm'd (temp={criterion.logit_norm_temperature}) real_class_prob(min/mean/max) "
                f"{diag_normed_min:.4f}/{diag_normed_mean:.4f}/{diag_normed_max:.4f}",
                flush=True,
            )
            oq = last_output_queries_stats
            print(
                f"    [diag] output_queries (class_head's input) "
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
            logits_str = "  ".join(
                f"q{i}=[{pair[0]:.3f},{pair[1]:.3f}]" for i, pair in enumerate(raw_logits_sample)
            )
            print(f"    [diag] raw class_logits, first 10 queries (real,no-object): {logits_str}", flush=True)
            print(
                f"    [diag] query_updater bias_norm {query_updater_bias_norm:.4f}  "
                f"weight_norm {query_updater_weight_norm:.4f}  "
                f"q (Q^lrn) weight_norm {q_lrn_norm:.4f}",
                flush=True,
            )
            mq = last_match_quality
            if mq:
                print(
                    f"    [diag] matcher quality (last local video): num_matched {mq['num_matched']}  "
                    f"IoU(min/mean/max) {mq['iou_min']:.4f}/{mq['iou_mean']:.4f}/{mq['iou_max']:.4f}  "
                    f"matched-query real_class_prob raw(mean) {mq['matched_real_class_prob_mean']:.4f}  "
                    f"LogitNorm'd(mean) {mq['matched_real_class_prob_normed_mean']:.4f}",
                    flush=True,
                )
            else:
                print("    [diag] matcher quality (last local video): no GT tracks in this clip", flush=True)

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

