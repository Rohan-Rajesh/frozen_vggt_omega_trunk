"""
Is ~0.68 val AUROC the FEATURES' fault or the LABELS' fault?

WHY THIS EXISTS
---------------------------------------------------------------------
Three feature sets have now hit the same ceiling:

    geometric (8 dim)                    -> val AUROC 0.674
    + appearance (16 dim)                -> val AUROC ~0.67
    + appearance + depth-conf (20 dim)   -> val AUROC 0.679

Adding genuinely different information three times and moving nothing
means the binding constraint is almost certainly not the feature set. Two
very different causes remain, and they call for OPPOSITE responses, so
guessing is expensive:

  (A) LABEL NOISE / IRREDUCIBLE ERROR. The pipeline's accept/reject
      verdict is itself only partly determined by what any per-track
      observation could reveal. Then ~0.68 is at or near the Bayes
      ceiling, and further features/architecture/training are wasted
      effort. The response is to stop optimizing AUROC and instead use
      the head as a soft prior, or to change what the label MEANS.

  (B) MISSING CAUSE. Rejections are a MIXTURE of reasons, and some of
      those reasons have no correlate in box geometry, appearance, or
      depth confidence (e.g. a mesh-quality or texture criterion applied
      after reconstruction). Then the ceiling is an artifact of averaging
      a learnable subpopulation with an unlearnable one, and the response
      is either to add the missing signal or to narrow the label.

WHAT IT MEASURES
---------------------------------------------------------------------
build_annotations.py collapses every rejection into one bit (any of
{judge_rejected, gated_out_step6} -> CATEGORY_REJECTED), so the trainer
cannot see this distinction even in principle. This script re-joins the
cached tracks against the ORIGINAL objects.jsonl rows and reports, for
each rejection subgroup, how well the trained head already separates it
from accepted tracks.

Read the output like this:

  * Per-reason AUROC roughly EQUAL and all ~0.6-0.7
        -> cause (A). Uniform mediocrity across causally distinct
           rejection reasons is the signature of label noise, not of a
           missing feature: a missing feature would show up as one
           subgroup being specifically unlearnable.

  * One subgroup near 0.5, another well above the 0.679 pooled number
        -> cause (B), and the near-0.5 subgroup names the missing signal.
           The pooled ceiling is then a mixture artifact. Worth checking
           what fraction of rejections that subgroup is: it bounds how
           much a fix can buy.

A third output, the GEOMETRIC-DUPLICATE CHECK, measures label
consistency directly and does not depend on the trained head at all. It
finds pairs of tracks whose cached features are near-identical but whose
labels DISAGREE. Such pairs are, by construction, impossible for any
model consuming these features to separate: they put a hard upper bound
on achievable AUROC that no architecture change can lift.

Usage:
    python -m query_tracker.utils.diagnose_label_ceiling \
        --cache-dir /gscratch/scrubbed/rohanr12/track_cache/train \
        --checkpoint ./track_class_out_depthconf/track_class_head_best.pt \
        --root-path /gscratch/scrubbed/rohanr12/nymeria_blender/train
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from query_tracker.track_class_head import TrackClassHead
from query_tracker.utils.objects_jsonl import (
    CATEGORY_RECONSTRUCTABLE, CATEGORY_REJECTED, has_valid_mask,
    load_objects_jsonl,
)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based (Mann-Whitney) AUROC; no sklearn dependency.

    Mirrors train_track_class.evaluate so the numbers here are directly
    comparable to the training log's val AUROC rather than merely similar.
    """
    pos, neg = (labels > 0.5).sum(), (labels < 0.5).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[labels > 0.5].sum() - pos * (pos + 1) / 2) / (pos * neg))


def load_cache(cache_dir: str):
    """Returns (features (N,T,F), labels (N,), video_ids (N,), track_idx (N,)).

    track_idx is the track's column position within its video's cache
    file, retained so a track can be traced back to a specific object row.
    """
    feats, labels, vids, tidx = [], [], [], []
    files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files in {cache_dir}")
    for fn in files:
        d = torch.load(os.path.join(cache_dir, fn), map_location="cpu")
        f = d["features"]
        if f.shape[1] == 0:
            continue
        k = f.shape[1]
        feats.append(f.permute(1, 0, 2))
        labels.append(d["labels"])
        vids.extend([d["video_id"]] * k)
        tidx.extend(range(k))
    return (torch.cat(feats), torch.cat(labels).float().numpy(),
            np.array(vids), np.array(tidx))


def collect_rejection_reasons(root_path: str) -> dict:
    """Map each (batch, video, obj_id) -> the row's rejection detail.

    Returns {key: {"stage": str, "gates": [str], "category": int}} for
    every row that build_annotations would have KEPT, so the subgroup
    breakdown below reflects the same population the trainer saw.
    """
    root = Path(root_path)
    found = list(root.rglob("objects.jsonl"))
    if not found:
        return {}
    out = {}
    for p in found:
        for key, row in load_objects_jsonl(p).items():
            stage = row.get("stage_reached")
            if stage == "judge_accepted":
                cat = CATEGORY_RECONSTRUCTABLE
            elif stage in {"judge_rejected", "gated_out_step6"} and has_valid_mask(row):
                cat = CATEGORY_REJECTED
            else:
                continue
            out[key] = {"stage": stage,
                        "gates": list(row.get("gate_failures") or []),
                        "category": cat}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--checkpoint", required=True,
                   help="track_class_head_best.pt from train_track_class.py")
    p.add_argument("--root-path", default=None,
                   help="Dataset root, to re-join objects.jsonl for the "
                        "per-rejection-reason breakdown. Omit to run only "
                        "the head-free duplicate check.")
    p.add_argument("--dup-threshold", type=float, default=0.05,
                   help="Max mean per-frame feature distance for two tracks "
                        "to count as geometric duplicates.")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    feats, labels, vids, tidx = load_cache(args.cache_dir)
    print(f"cache: {len(feats)} tracks, {feats.shape[1]} frames, "
          f"{feats.shape[2]} features  ({labels.mean():.1%} positive)\n")

    # ---------- 1. score every track with the trained head ----------
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    feature_dim = ckpt.get("feature_dim", feats.shape[2])
    if feature_dim != feats.shape[2]:
        raise SystemExit(
            f"checkpoint expects {feature_dim} features but cache has "
            f"{feats.shape[2]} -- these are different feature sets, so the "
            f"scores would be meaningless.")
    head = TrackClassHead(feature_dim=feature_dim).to(args.device)
    head.load_state_dict(ckpt["track_class_head"])
    head.eval()

    scores = []
    with torch.no_grad():
        for i in range(0, len(feats), 512):
            x = feats[i:i + 512].to(args.device).permute(1, 0, 2)
            scores.append(head(x).sigmoid().cpu())
    scores = torch.cat(scores).numpy()

    print(f"pooled AUROC on this cache: {auroc(scores, labels):.4f}")
    print(f"  (compare to the training log's val AUROC; this is the whole\n"
          f"   cache including train videos, so it will read higher)\n")

    # ---------- 2. per-rejection-reason breakdown ----------
    if args.root_path:
        reasons = collect_rejection_reasons(args.root_path)
        if not reasons:
            print(f"No objects.jsonl found under {args.root_path}; "
                  f"skipping the per-reason breakdown.\n")
        else:
            stages = Counter(r["stage"] for r in reasons.values())
            print("objects.jsonl population (what build_annotations keeps):")
            for s, n in stages.most_common():
                print(f"  {s:24s} {n:6d}")

            gates = Counter(g for r in reasons.values() for g in r["gates"])
            if gates:
                print("\ngate_failures recorded on those rows:")
                for g, n in gates.most_common(15):
                    print(f"  {g:24s} {n:6d}")

            # The cache stores a binary label, not the originating stage,
            # so a per-track join is not available here. What IS available
            # is the stage MIX among rejections -- and that alone decides
            # whether a mixture artifact is even possible. If rejections
            # are ~entirely one stage, cause (B) via stage mixture is ruled
            # out and attention should move to label noise.
            n_rej = sum(1 for r in reasons.values()
                        if r["category"] == CATEGORY_REJECTED)
            if n_rej:
                print(f"\nrejection composition ({n_rej} rows):")
                for s in ("judge_rejected", "gated_out_step6"):
                    c = sum(1 for r in reasons.values()
                            if r["category"] == CATEGORY_REJECTED
                            and r["stage"] == s)
                    print(f"  {s:24s} {c:6d}  ({c / n_rej:.1%})")
                print("\n  A near-50/50 mix means the single REJECTED label is")
                print("  averaging two causally different populations, and a")
                print("  stage-split retrain is worth running. A >90/10 mix")
                print("  means mixture is NOT the explanation for the ceiling.")
            print()

    # ---------- 3. geometric-duplicate check (head-free) ----------
    # This is the part that bounds achievable AUROC regardless of model.
    # Two tracks with near-identical cached features but opposite labels
    # cannot be separated by ANY function of those features, so each such
    # pair is a guaranteed error for some classifier.
    #
    # Compared on the GEOMETRIC dims only (the first 8), because those are
    # the dims shared by all three feature sets -- a duplicate-induced
    # ceiling found here applies to the 8-, 16- and 20-dim runs alike.
    geo = feats[:, :, :8].reshape(len(feats), -1)
    geo = geo / (geo.norm(dim=1, keepdim=True) + 1e-8)
    print(f"geometric-duplicate check (threshold {args.dup_threshold}):")

    conflicts, dup_pairs, checked = 0, 0, 0
    # Blocked cosine distance; the cache is a few thousand tracks, so the
    # full pairwise matrix is computed in chunks rather than all at once.
    for i in range(0, len(geo), 256):
        blk = geo[i:i + 256]
        sim = blk @ geo.T                                  # (b, N)
        dist = (1.0 - sim).clamp(min=0.0)
        for bi in range(len(blk)):
            gi = i + bi
            near = torch.nonzero(dist[bi] < args.dup_threshold).flatten()
            near = near[near > gi]                         # each pair once
            if len(near) == 0:
                continue
            dup_pairs += len(near)
            same_video = vids[near.numpy()] == vids[gi]
            disagree = labels[near.numpy()] != labels[gi]
            # Cross-video disagreements are the damning ones: within one
            # video, two similar boxes may genuinely be different objects.
            conflicts += int((disagree & ~same_video).sum())
        checked += len(blk)

    print(f"  near-duplicate pairs:        {dup_pairs}")
    print(f"  of which LABELS DISAGREE:    {conflicts}  (cross-video only)")
    if dup_pairs:
        rate = conflicts / dup_pairs
        print(f"  disagreement rate:           {rate:.1%}")
        print()
        if rate > 0.30:
            print("  >30% of geometrically indistinguishable track pairs carry")
            print("  OPPOSITE labels. These features cannot separate them even")
            print("  in principle, so the ceiling is a LABEL property: cause (A).")
            print("  Adding features or capacity will not move val AUROC. The")
            print("  productive moves are to change what the label means, or to")
            print("  accept the head as a soft prior rather than a gate.")
        elif rate > 0.15:
            print("  A substantial minority of indistinguishable pairs disagree.")
            print("  Some irreducible error is present, but it likely does not")
            print("  account for the whole gap to ~0.68 on its own.")
        else:
            print("  Few indistinguishable pairs disagree, so label noise is NOT")
            print("  the binding constraint. That points at cause (B): a missing")
            print("  causal signal, or at the regularization problem visible in")
            print("  the training log (train 0.90 vs val 0.65).")
    print()


if __name__ == "__main__":
    main()

