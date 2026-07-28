"""
Training loop for QueryTracker: frozen VGGT-Omega aggregator + QueryHead,
trained with VideoSetCriterion (classification CE + mask BCE + mask dice,
matched via ConsistentHungarianMatcher) and the AdamW + two-stage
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

The #1 correctness trap with this approach: VideoSetCriterion's mask losses
(loss_mask, loss_dice) are normalized by `num_masks` (total GT track count)
*inside* the loss, before backward(). If each video's backward() call uses
that video's own local num_masks, summing gradients across an accumulation
window computes sum(loss_i / num_masks_i), NOT sum(loss_i) / sum(num_masks_i)
-- these differ whenever num_masks varies across videos in the window (e.g.
one video with 1 track, another with 8), and only the latter matches what a
true batched loss would produce. loss_ce does NOT have this problem: its
normalizer (num_frames * num_queries) is a fixed training-config constant,
identical for every video, so per-video means already sum consistently.

Fix: a two-pass accumulation window. Pass 1 peeks at every video's
`labels` tensor (already loaded by the dataloader -- no model forward
needed) to compute the window-wide num_masks total upfront. Pass 2 runs one
forward+backward per video, passing that SAME fixed total into
VideoSetCriterion.forward(..., num_masks=window_num_masks) instead of
letting it default to each video's own count. This exactly reproduces the
gradient a true batched loss would produce, while still only ever holding
one video's forward-pass activations in memory at a time.

A second, independent instance of the same trap was found in loss_ce:
F.cross_entropy's class-weighted reduction="mean" divides by
sum(empty_weight[target_class]) *within that call*, which -- unlike
loss_ce's num_frames*num_queries normalizer, which IS a fixed constant --
varies with each video's matched-vs-unmatched query composition (verified
empirically: per-video means do not sum to the batched weighted mean when
GT track counts differ). Fixed the same way: VideoSetCriterion now exposes
`ce_normalizer_for(num_frames, num_queries, targets)`, computable in pass 1
with no model forward (it depends only on num_frames, num_queries, and each
video's GT track count -- not on which queries end up matched or on any
prediction content), and `loss_labels`/`forward` accept an explicit
`ce_normalizer` override the same way they accept `num_masks`.
"""

import argparse
import datetime
import time

import torch

from query_tracker.config import CONFIG
from query_tracker.criterion import VideoSetCriterion
from query_tracker.consistent_matcher import ConsistentHungarianMatcher
from query_tracker.eval import run_evaluation
from query_tracker.optim import build_optimizer, build_scheduler
from query_tracker.query_tracker import QueryTracker, build_dataloader_from_root


def _to_device(sample: dict, device: torch.device) -> dict:
    return {
        **sample,
        "image": sample["image"].to(device),
        "masks": sample["masks"].to(device),
        "labels": sample["labels"].to(device),
    }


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

    model = QueryTracker(
        checkpoint_path=vggt_checkpoint_path,
        patch_size=patch_size,
        query_head_checkpoint_path=videomt_checkpoint_path or None,
    ).to(device)

    matcher = ConsistentHungarianMatcher()
    criterion = VideoSetCriterion(matcher=matcher).to(device)

    dataloader = build_dataloader_from_root(
        train_root_path,
        num_frames=num_frames,
        batch_size=1,
        is_train=True,
        image_resolution=image_resolution,
        patch_size=patch_size,
    )

    optimizer = build_optimizer(model)
    scheduler = build_scheduler(optimizer, max_iters=max_iters)

    data_iter = _infinite(dataloader)
    step = 0
    train_start = time.perf_counter()
    while step < max_iters:
        window = [_to_device(next(data_iter)[0], device) for _ in range(effective_batch_size)]

        # Pass 1: window-wide loss normalizers, no model forward needed.
        window_targets = [{"labels": sample["labels"]} for sample in window]
        window_num_masks = max(sum(len(t["labels"]) for t in window_targets), 1)
        window_ce_normalizer = criterion.ce_normalizer_for(
            num_frames=num_frames, num_queries=model.query_head.num_queries, targets=window_targets
        )

        optimizer.zero_grad(set_to_none=True)
        window_losses = {"loss_ce": 0.0, "loss_mask": 0.0, "loss_dice": 0.0}

        # Pass 2: one forward+backward per video, sharing the fixed normalizers.
        for sample in window:
            patch_h = sample["height"] // patch_size
            patch_w = sample["width"] // patch_size

            outputs = model(sample["image"], patch_h, patch_w)
            targets = [{"labels": sample["labels"], "masks": sample["masks"]}]

            losses = criterion(
                outputs, targets, num_masks=window_num_masks, ce_normalizer=window_ce_normalizer
            )
            weighted = sum(criterion.weight_dict[k] * v for k, v in losses.items())
            # Divide by effective_batch_size so per-video backward() calls sum to
            # the same total gradient a single batched loss.backward() would give
            # (loss_ce is already a per-video mean over a fixed-size tensor; this
            # additional /effective_batch_size makes it a mean over the window
            # too, consistent with loss_mask/loss_dice's window-wide normalization).
            (weighted / effective_batch_size).backward()

            for k, v in losses.items():
                window_losses[k] += v.item() / effective_batch_size

        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=CONFIG.optim.grad_clip_max_norm
        )
        optimizer.step()
        scheduler.step()

        if step % log_every == 0:
            lr = optimizer.param_groups[0]["lr"]
            total_loss = sum(window_losses.values())
            elapsed = time.perf_counter() - train_start
            per_iter = elapsed / (step + 1)
            eta = datetime.timedelta(seconds=int(per_iter * (max_iters - step - 1)))
            print(
                f"iter {step:6d}/{max_iters}  eta {eta}  "
                f"total_loss {total_loss:.4f}  "
                f"loss_ce {window_losses['loss_ce']:.4f}  "
                f"loss_mask {window_losses['loss_mask']:.4f}  "
                f"loss_dice {window_losses['loss_dice']:.4f}  "
                f"lr {lr:.3e}",
                flush=True,
            )

        if checkpoint_every and step > 0 and step % checkpoint_every == 0:
            _save_checkpoint(model, optimizer, scheduler, step, output_dir)

        if eval_every and test_root_path and step > 0 and step % eval_every == 0:
            _run_periodic_eval(model, test_root_path, step, num_frames, image_resolution, patch_size, device)

        step += 1

    _save_checkpoint(model, optimizer, scheduler, step, output_dir)
    if test_root_path:
        _run_periodic_eval(model, test_root_path, step, num_frames, image_resolution, patch_size, device)


def _infinite(dataloader: torch.utils.data.DataLoader):
    while True:
        yield from dataloader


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
    import os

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
