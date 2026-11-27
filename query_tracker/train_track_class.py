"""
Phase-2 trainer: TrackClassHead on a cached track dataset.

Replaces running phase 2 inside train.py. Two things change, and the first
is the one that matters:

1. LONG SPANS. train.py feeds CONFIG.data.num_frames-length clips (5
   frames), but reconstructability is a WHOLE-VIDEO property -- so two
   clips from the same video carried the same label regardless of whether
   that clip actually showed the object being well-covered. A large share
   of examples were effectively mislabeled, capping achievable loss. The
   cache (utils/build_track_cache.py) instead stores features STRIDED
   ACROSS THE ENTIRE VIDEO, so the span the head sees is the span the label
   refers to.

2. SPEED. With the frozen aggregator out of the loop, a step is a
   64-wide 2-layer transformer over <=max_frames tokens. Whole runs take
   minutes, which is what makes feature-set ablations practical rather
   than hypothetical.

The checkpoint written here contains ONLY track_class_head.* weights, so
merge_track_class_checkpoint.py exists to fold it back into a full
QueryTracker checkpoint for inference.

Usage:
    python -m query_tracker.train_track_class \
        --cache-dir ./track_cache/train \
        --val-cache-dir ./track_cache/val \
        --output-dir ./track_class_out \
        --iters 3000 --lr 1e-3
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from query_tracker.config import CONFIG
from query_tracker.track_class_head import (
    APPEARANCE_DIM, DEPTH_CONF_DIM, TRACK_FEATURE_DIM, TrackClassHead,
)


def load_cache(cache_dir: str):
    """Returns (features, labels, video_ids, stages, sources, targets),
    features (N, T, F), targets (N,) float with NaN where none resolved.

    video_ids is retained so the train/val split can be done BY VIDEO.
    Splitting by track would leak: tracks from one video share a scene,
    lighting and camera path, and the measured mean is 2.49 tracks per
    video, so a random track split would put near-duplicates on both sides
    and report an optimistic validation number.
    """
    feats, labels, vids, stages, sources, targets = [], [], [], [], [], []
    files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files in {cache_dir}")
    for fn in files:
        d = torch.load(os.path.join(cache_dir, fn), map_location="cpu")
        f = d["features"]                      # (T, K, F)
        if f.shape[1] == 0:
            continue
        k = f.shape[1]
        feats.append(f.permute(1, 0, 2))       # (K, T, F)
        labels.append(d["labels"])
        # Caches built before the regression conversion have no "targets".
        # All-NaN rather than absent, so the shapes always line up and the
        # task check below can report "0 of N tracks" instead of KeyError.
        t = d.get("targets")
        targets.append(t.float() if t is not None
                       else torch.full((k,), float("nan")))
        vids.extend([d["video_id"]] * k)
        # Caches built before provenance was recorded have neither key;
        # fill with None so --label-mode can report a clear error rather
        # than silently selecting nothing.
        stages.extend(d.get("stages") or [None] * k)
        sources.extend(d.get("sources") or [None] * k)
    if not feats:
        raise ValueError(f"{cache_dir} contained no tracks")
    return (torch.cat(feats), torch.cat(labels).float(), np.array(vids),
            np.array(stages, dtype=object), np.array(sources, dtype=object),
            torch.cat(targets).float())


def select_population(labels, stages, sources, mode: str, source: str | None):
    """Boolean mask over tracks for the requested label definition.

    WHY THIS EXISTS
    -----------------------------------------------------------------
    The cached label is one bit: accepted (1) vs rejected (0). Measured
    against the pipelines' own objects.jsonl, that bit is not one decision:

        source      accept rate   judge_rejected   gated_out_step6
        Nymeria        65.2%           86%              14%
        synthetic      27.9%           10%              90%

    So "rejected" means "a judge model disliked it" for most Nymeria rows
    and "a numeric gate tripped" for almost all synthetic rows, and the
    two sources' base rates differ 2.3x. Training on the union asks the
    head to predict, in part, WHICH PIPELINE produced a track -- which no
    box, appearance or depth feature can reveal. That is a plausible cause
    of the ~0.67 val AUROC plateau observed across three feature sets.

    Modes:
      all                 every cached track (the original behaviour).
      judge-only          judge_accepted vs judge_rejected; drops
                          gated_out_step6. One coherent decision -- "did
                          the judge like it" -- at the cost of the
                          gate-rejected rows. gated_out_step6 is a
                          threshold on measurable quantities, so it is
                          arguably something to COMPUTE rather than learn.
      gate-only           judge_accepted vs gated_out_step6; the
                          complementary population, useful as a contrast:
                          if this trains well and judge-only does not, the
                          head is learning the gate, not the judgement.
      single-source       every track from --source only, label unchanged.
                          Isolates one pipeline's standard.
    """
    n = len(labels)
    if mode == "all":
        mask = np.ones(n, dtype=bool)
    elif mode in ("judge-only", "gate-only"):
        keep_stage = "judge_rejected" if mode == "judge-only" else "gated_out_step6"
        # Positives are judge_accepted regardless of mode; only the
        # NEGATIVE population changes.
        mask = ((labels.numpy() > 0.5) & (stages == "judge_accepted")) | \
               ((labels.numpy() < 0.5) & (stages == keep_stage))
    elif mode == "single-source":
        if not source:
            raise SystemExit("--label-mode single-source requires --source")
        mask = sources == source
    else:
        raise SystemExit(f"unknown --label-mode {mode}")

    if mode != "all" and not mask.any():
        known_stages = sorted({s for s in stages.tolist() if s})
        known_sources = sorted({s for s in sources.tolist() if s})
        raise SystemExit(
            f"--label-mode {mode} selected 0 tracks.\n"
            f"  stages present in cache:  {known_stages or '(none -- cache predates provenance)'}\n"
            f"  sources present in cache: {known_sources or '(none -- cache predates provenance)'}\n"
            f"If both are empty, rebuild the cache with the current "
            f"build_track_cache.py (and annotations built by the current "
            f"build_annotations.py, which records stage_reached/source).")
    return mask


def split_by_video(vids: np.ndarray, val_frac: float, seed: int):
    uniq = np.unique(vids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_set = set(uniq[:n_val].tolist())
    is_val = np.array([v in val_set for v in vids])
    return ~is_val, is_val


@torch.no_grad()
def evaluate(head, feats, labels, device, batch=512):
    """Returns (loss, accuracy, separation, auroc).

    separation = mean p(accepted) - mean p(rejected). It is the primary
    metric here: accuracy can look respectable while the head merely
    predicts the class prior, whereas separation cannot be obtained that
    way. AUROC is reported alongside because it is threshold-free, which
    matters when the head's absolute calibration is still poor.
    """
    head.eval()
    probs = []
    for i in range(0, len(feats), batch):
        x = feats[i:i + batch].to(device).permute(1, 0, 2)   # (T, B, F)
        probs.append(head(x).sigmoid().cpu())
    probs = torch.cat(probs)
    loss = F.binary_cross_entropy(probs.clamp(1e-6, 1 - 1e-6), labels).item()
    acc = ((probs > 0.5).float() == labels).float().mean().item()

    pos, neg = probs[labels > 0.5], probs[labels < 0.5]
    sep = (pos.mean() - neg.mean()).item() if len(pos) and len(neg) else float("nan")
    if len(pos) and len(neg):
        # Rank-based AUROC (Mann-Whitney), no sklearn dependency.
        order = torch.argsort(probs)
        ranks = torch.empty_like(order, dtype=torch.float)
        ranks[order] = torch.arange(1, len(probs) + 1, dtype=torch.float)
        auroc = ((ranks[labels > 0.5].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg))).item()
    else:
        auroc = float("nan")
    head.train()
    return loss, acc, sep, auroc


@torch.no_grad()
def evaluate_regression(head, feats, targets, device, batch=512):
    """Returns (loss, mae, spearman, r2) for the continuous target.

    SPEARMAN IS THE PRIMARY METRIC, mirroring the probe so the two are
    directly comparable (probe reference on GT boxes: rho +0.401, R^2
    +0.135). R^2 is reported because it is the one number that can go
    NEGATIVE: a head that predicts the training mean for every track
    scores R^2 = 0, so a negative value means actively worse than the
    constant predictor -- which rank correlation alone would not reveal.

    MAE is in the target's own units (a surface fraction in [0, 1]), which
    is what makes a result interpretable: "off by 0.12 of the fraction" is
    a claim about the world, whereas a Huber loss value is not.
    """
    head.eval()
    preds = []
    for i in range(0, len(feats), batch):
        x = feats[i:i + batch].to(device).permute(1, 0, 2)   # (T, B, F)
        preds.append(head(x).cpu())
    preds = torch.cat(preds)
    loss = F.huber_loss(preds, targets, delta=0.1).item()
    mae = (preds - targets).abs().mean().item()

    # R^2 against the variance of THESE targets. Guard the degenerate
    # case: a split where every target is identical has zero variance and
    # no R^2 is defined for it.
    ss_res = ((preds - targets) ** 2).sum().item()
    ss_tot = ((targets - targets.mean()) ** 2).sum().item()
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    rho = _spearman(preds, targets)
    head.train()
    return loss, mae, rho, r2


def _rankdata(x: torch.Tensor) -> torch.Tensor:
    """Average ranks, ties shared. Ties matter here: the target has mass at
    0.0 and 1.0 (fully occluded / fully visible), and ordinal ranking of a
    tied block would invent an ordering and inflate rho."""
    n = len(x)
    order = torch.argsort(x)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = torch.arange(1, n + 1, dtype=torch.float64)
    xs = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return ranks


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = _rankdata(a.double()), _rankdata(b.double())
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = (ra.norm() * rb.norm()).item()
    return (ra @ rb).item() / denom if denom > 0 else float("nan")


@torch.no_grad()
def interpretable_report(head, feats, targets, device, train_mean,
                         thresholds=(0.3, 0.5, 0.7), batch=512):
    """Print metrics a reader can reason about, for the FINAL report rather
    than the per-step log.

    WHY THESE AND NOT JUST rho/R^2. Spearman +0.40 is not a claim anyone can
    size. Three framings, each answering a different question:

      1. ERROR IN TARGET UNITS (MAE, median, within-X fractions). The target
         is a fraction in [0,1], so "off by 0.11" and "68% within 0.10" are
         directly meaningful. Reported against the CONSTANT-PREDICTOR
         baseline, because a model that cannot beat "always guess the train
         mean" has learned nothing regardless of how its loss looks.

      2. THRESHOLD AUROC. Binarizes the TRUTH at tau and ranks by the
         model's CONTINUOUS score (predictions are never thresholded --
         AUROC sweeps all score cutoffs internally, which is what makes it
         threshold-free). This measures ranking quality while ignoring
         calibration, which matters here because this head ranks well
         (rho +0.40) and calibrates poorly (R^2 +0.14). A systematic
         compression of predictions toward the mean costs AUROC nothing and
         costs MAE a great deal, so the two together say more than either.
         It is also the only number COMPARABLE to the binary run's 0.683.

      3. A SWEEP, not one tau. Picking the single best threshold after
         seeing results is selection. The sweep shows threshold
         sensitivity, and the per-tau positive count shows where the metric
         becomes unstable (a tau with <40 positives is not reportable).

    CAUTION ON NAMING: tau is a threshold on gt_surface_visibility_fraction,
    NOT on reconstructability. 1226 rejected-stage objects carry a surface
    fraction, so "surface visibility >= 0.5" is not a restatement of the
    judge's accept bit. Report it as such.
    """
    head.eval()
    preds = []
    for i in range(0, len(feats), batch):
        x = feats[i:i + batch].to(device).permute(1, 0, 2)
        preds.append(head(x).cpu())
    preds = torch.cat(preds).double()
    t = targets.double()
    head.train()

    err = (preds - t).abs()
    base_err = (t - train_mean).abs()
    n = len(t)

    print("\n" + "=" * 70)
    print(f"INTERPRETABLE METRICS  ({n} val tracks)")
    print("=" * 70)

    print("\nError in target units (a surface fraction in [0,1]):")
    print(f"  MAE                {err.mean():.4f}   "
          f"baseline {base_err.mean():.4f}  "
          f"({100.0 * (1 - err.mean() / base_err.mean()):+.1f}% vs constant predictor)")
    print(f"  median abs error   {err.median():.4f}   "
          f"baseline {base_err.median():.4f}")
    print(f"  RMSE               {(preds - t).pow(2).mean().sqrt():.4f}")
    for tol in (0.05, 0.10, 0.20):
        print(f"  within {tol:.2f}        {100.0 * (err <= tol).double().mean():5.1f}%   "
              f"baseline {100.0 * (base_err <= tol).double().mean():5.1f}%")

    print("\nThreshold AUROC -- truth binarized at tau, model score kept")
    print("continuous (identifying tracks with >= tau surface visibility):")
    print(f"  {'tau':>5}  {'pos':>5}  {'neg':>5}  {'AUROC':>7}  {'AP':>7}  note")
    for tau in thresholds:
        y = (t >= tau)
        npos, nneg = int(y.sum()), int((~y).sum())
        if npos == 0 or nneg == 0:
            print(f"  {tau:5.2f}  {npos:5d}  {nneg:5d}  {'n/a':>7}  {'n/a':>7}  "
                  f"one class empty")
            continue
        auroc = _auroc(preds, y)
        ap = _average_precision(preds, y)
        # A class smaller than ~40 makes these too noisy to report.
        small = min(npos, nneg)
        note = "UNSTABLE (small class)" if small < 40 else ""
        print(f"  {tau:5.2f}  {npos:5d}  {nneg:5d}  {auroc:7.3f}  {ap:7.3f}  {note}")
    print(f"\n  AUROC 0.5 = chance. The binary run on the judge's accept/reject")
    print(f"  bit reached 0.683 -- but that is a DIFFERENT label, so treat it as")
    print(f"  context, not a controlled comparison.")
    print(f"  AP's chance level is the positive RATE, which differs per tau.")
    print("=" * 70)


def _auroc(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    """Rank-based (Mann-Whitney) AUROC with TIE CORRECTION via average
    ranks -- _rankdata, the same machinery Spearman uses. Ties matter: a
    model that outputs the same value for many tracks would otherwise get
    credit from an arbitrary ordering within the tied block."""
    npos = int(pos_mask.sum()); nneg = int((~pos_mask).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = _rankdata(scores.double())
    return ((r[pos_mask].sum().item() - npos * (npos + 1) / 2.0)
            / (npos * nneg))


def _average_precision(scores: torch.Tensor, pos_mask: torch.Tensor) -> float:
    """AP = area under precision-recall, by the step-wise sum
    sum_k (R_k - R_{k-1}) * P_k -- sklearn's definition, NOT the
    interpolated VOC-2007 variant, which reads ~0.01-0.03 higher.

    Reported alongside AUROC because the two diverge when classes are
    imbalanced: AUROC's chance level is always 0.5, while AP's is the
    positive rate, so AP is the stricter read at a tau where positives
    are scarce.
    """
    npos = int(pos_mask.sum())
    if npos == 0:
        return float("nan")
    order = torch.argsort(scores, descending=True)
    s = scores.double()[order]
    y = pos_mask[order].double()
    tp = torch.cumsum(y, dim=0)
    idx = torch.arange(1, len(y) + 1, dtype=torch.float64)

    # TIES MUST BE COLLAPSED. A score cutoff cannot split tied scores, so
    # precision/recall are only defined at the LAST index of each tied run;
    # evaluating mid-run credits an arbitrary argsort ordering. Measured
    # against sklearn before this fix: AP read 0.035 too high on tied
    # scores, and 0.525 instead of 0.490 when every score was identical
    # (where the only defensible answer is the positive rate).
    if len(s) > 1:
        is_last = torch.ones(len(s), dtype=torch.bool)
        is_last[:-1] = s[:-1] != s[1:]
    else:
        is_last = torch.ones(1, dtype=torch.bool)
    tp_l, idx_l, = tp[is_last], idx[is_last]
    precision = tp_l / idx_l
    recall = tp_l / npos
    prev_recall = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
    return ((recall - prev_recall) * precision).sum().item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--task", default="classification",
                   choices=["classification", "regression"],
                   help="classification: BCE on the binary accept/reject bit (the "
                        "original behaviour). regression: Huber on the cache's "
                        "continuous 'targets' (gt_surface_visibility_fraction), "
                        "scored by Spearman/R^2. Regression needs a cache built "
                        "with build_track_cache.py --targets-jsonl.")
    p.add_argument("--huber-delta", type=float, default=0.1,
                   help="Huber transition point, in TARGET units. The target is a "
                        "fraction in [0,1], so 0.1 means errors beyond a tenth of "
                        "the range are penalized linearly rather than quadratically "
                        "-- deliberately robust, because the label is a measured "
                        "quantity with its own noise.")
    p.add_argument("--val-cache-dir", default=None,
                   help="Separate cache for validation. If omitted, --val-frac of "
                        "--cache-dir's VIDEOS is held out (never a track-level split).")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--label-mode", default="all",
                   choices=["all", "judge-only", "gate-only", "single-source"],
                   help="Which population to train on. See select_population: the "
                        "cached accept/reject bit pools two pipelines that reject "
                        "through different mechanisms and accept at 65.2%% vs 27.9%%, "
                        "so 'all' trains on a target that partly encodes source.")
    p.add_argument("--source", default=None,
                   help="Source tag for --label-mode single-source (e.g. nymeria).")
    p.add_argument("--video-ids", default=None,
                   help="Path to a file of merged video_ids (one per line) to keep. "
                        "Lets a MERGED cache be restricted to one source WITHOUT "
                        "rebuilding it: --label-mode single-source needs the "
                        "'sources' field that only a provenance-era cache carries, "
                        "whereas video_id is present in every cache ever written. "
                        "Derive the list by matching the merged annotations.json's "
                        "file_names against a per-source annotations.json (see "
                        "utils/source_video_ids.py). Applied before --label-mode.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=CONFIG.train.device)
    # --- capacity / regularization knobs -------------------------------
    # Separate from the CONFIG defaults so an ablation can be run from the
    # command line without editing config.json, which phase-1 also reads.
    p.add_argument("--hidden-dim", type=int, default=CONFIG.model.track_class_hidden_dim,
                   help="Transformer width (default 64). Halving this to 32 with "
                        "--num-layers 1 takes the head from ~72k to ~12k params.")
    p.add_argument("--num-layers", type=int, default=CONFIG.model.track_class_layers)
    p.add_argument("--num-heads", type=int, default=CONFIG.model.track_class_heads)
    p.add_argument("--dropout", type=float, default=CONFIG.model.track_class_dropout,
                   help="Dropout inside the transformer layers (default 0.1).")
    p.add_argument("--feature-dropout", type=float, default=0.0,
                   help="Per-track CHANNEL dropout on the raw input features. "
                        "Zeroes a whole feature for all frames of a track, so it "
                        "cannot be recovered across time. 0.2-0.3 is a reasonable "
                        "probe of whether the head leans on a few dims.")
    p.add_argument("--label-smoothing", type=float, default=0.0,
                   help="Pull BCE targets toward 0.5 by this much. Appropriate when "
                        "the LABELS themselves are noisy (a judge verdict that is "
                        "not perfectly reproducible), since it stops the head from "
                        "driving logits to +-inf on examples that may be mislabeled.")
    args = p.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    feats, labels, vids, stages, sources, targets = load_cache(args.cache_dir)
    n_all = len(feats)

    regression = args.task == "regression"
    if regression and args.label_mode != "all":
        # select_population filters on the accept/reject BIT and the stage
        # that produced it. Under regression the supervision is the measured
        # fraction, and a target-only track legitimately has label -1 and no
        # stage -- so these modes would silently discard valid regression
        # data on grounds that no longer apply.
        raise SystemExit(
            f"--label-mode {args.label_mode} is a CLASSIFICATION filter (it "
            f"selects on the accept/reject bit and its originating stage) and "
            f"does not apply to --task regression. Use --label-mode all.")
    if not regression:
        # A cache built for regression can hold tracks kept ONLY because they
        # resolved a continuous target; build_track_cache leaves those at
        # label -1 rather than fabricating a negative. evaluate() tests
        # `labels < 0.5` for the negative class, so an unfiltered -1 would be
        # counted as a rejected example and quietly corrupt AUROC and
        # separation. Drop them here instead.
        labelled = labels >= 0
        n_unlab = int((~labelled).sum())
        if n_unlab:
            print(f"--task classification: dropping {n_unlab}/{n_all} track(s) "
                  f"with no binary label (kept for their regression target only)")
            feats, labels, vids = feats[labelled], labels[labelled], vids[labelled.numpy()]
            stages, sources = stages[labelled.numpy()], sources[labelled.numpy()]
            targets = targets[labelled]
            n_all = len(feats)
            if n_all == 0:
                raise SystemExit(
                    "every cached track lacks a binary label -- this is a "
                    "regression-only cache. Use --task regression.")
    if regression:
        # Drop tracks with no continuous target BEFORE anything else. NaN in
        # a Huber loss propagates to every parameter in the batch, so a
        # single unmasked row silently destroys the whole run rather than
        # contributing a bad gradient of its own.
        finite = torch.isfinite(targets)
        n_finite = int(finite.sum())
        if n_finite == 0:
            raise SystemExit(
                f"--task regression but NONE of {n_all} cached tracks carry a "
                f"finite target. This cache was built without --targets-jsonl "
                f"(or its join keys did not resolve). Rebuild it with "
                f"build_track_cache.py --targets-jsonl <joined table>.")
        print(f"--task regression: {n_finite}/{n_all} track(s) carry a target "
              f"({100.0 * n_finite / n_all:.1f}%)")
        feats, labels, vids = feats[finite], labels[finite], vids[finite.numpy()]
        stages, sources = stages[finite.numpy()], sources[finite.numpy()]
        targets = targets[finite]
        n_all = len(feats)

    if args.video_ids:
        with open(args.video_ids) as f:
            keep_ids = {int(line) for line in f if line.strip()}
        vid_mask = np.array([int(v) in keep_ids for v in vids])
        if not vid_mask.any():
            raise SystemExit(
                f"--video-ids {args.video_ids} matched 0 of {n_all} cached tracks. "
                f"The file holds {len(keep_ids)} id(s); the cache spans "
                f"video_id {vids.min()}..{vids.max()}. These are MERGED ids -- a "
                f"list of per-source ids will not match.")
        feats, labels, vids = feats[vid_mask], labels[vid_mask], vids[vid_mask]
        stages, sources = stages[vid_mask], sources[vid_mask]
        targets = targets[torch.from_numpy(vid_mask)]
        print(f"--video-ids: kept {len(feats)}/{n_all} tracks from "
              f"{len(np.unique(vids))} video(s) ({labels.mean():.1%} positive)")
        n_all = len(feats)
    sel = select_population(labels, stages, sources, args.label_mode, args.source)
    feats, labels, vids = feats[sel], labels[sel], vids[sel]
    targets = targets[sel if isinstance(sel, torch.Tensor) else torch.from_numpy(np.asarray(sel))]
    if args.label_mode != "all":
        print(f"--label-mode {args.label_mode}: kept {len(feats)}/{n_all} tracks "
              f"({labels.mean():.1%} positive)")
        # The class balance after filtering is worth seeing explicitly:
        # judge-only drops gated_out_step6, which is 90% of the synthetic
        # source's negatives, so the positive rate can move a long way and
        # a very skewed result makes the AUROC harder to interpret.
    if args.val_cache_dir:
        tr_f, tr_l, tr_t = feats, labels, targets
        va_f, va_l, va_vids, va_stages, va_sources, va_t = load_cache(args.val_cache_dir)
        if regression:
            va_finite = torch.isfinite(va_t)
            if int(va_finite.sum()) == 0:
                raise SystemExit(
                    f"--val-cache-dir {args.val_cache_dir} has no track with a "
                    f"finite target -- it was built without --targets-jsonl.")
            va_f, va_l, va_t = va_f[va_finite], va_l[va_finite], va_t[va_finite]
            va_stages, va_sources = va_stages[va_finite.numpy()], va_sources[va_finite.numpy()]
        va_sel = select_population(va_l, va_stages, va_sources,
                                   args.label_mode, args.source)
        va_f, va_l = va_f[va_sel], va_l[va_sel]
        va_t = va_t[va_sel if isinstance(va_sel, torch.Tensor)
                    else torch.from_numpy(np.asarray(va_sel))]
    else:
        tr_mask, va_mask = split_by_video(vids, args.val_frac, args.seed)
        tr_f, tr_l = feats[tr_mask], labels[tr_mask]
        va_f, va_l = feats[va_mask], labels[va_mask]
        tr_t, va_t = targets[torch.from_numpy(tr_mask)], targets[torch.from_numpy(va_mask)]

    n_tr_vid = (len(np.unique(vids[tr_mask])) if not args.val_cache_dir
                else len(np.unique(vids)))
    if regression:
        print(f"train: {len(tr_f)} tracks from {n_tr_vid} videos  "
              f"target mean {tr_t.mean():.3f} std {tr_t.std():.3f}")
        print(f"val:   {len(va_f)} tracks  "
              f"target mean {va_t.mean():.3f} std {va_t.std():.3f}")
        # A val split whose target spread is much narrower than train's makes
        # R^2 look bad and rho unstable for reasons that have nothing to do
        # with the head. Worth seeing before interpreting any number.
        if va_t.std() < 0.5 * tr_t.std():
            print("  WARNING: val target spread is less than half of train's -- "
                  "R^2 and rho on this split are weakly determined.")
        # The constant predictor's error, which is the bar any result must
        # clear. R^2 = 0 and rho = NaN by construction.
        base_mae = (va_t - tr_t.mean()).abs().mean().item()
        print(f"  baseline (predict train mean {tr_t.mean():.3f}): "
              f"val MAE {base_mae:.4f}, R^2 0.000")
    else:
        print(f"train: {len(tr_f)} tracks ({tr_l.mean():.1%} positive) from "
              f"{n_tr_vid} videos")
        print(f"val:   {len(va_f)} tracks ({va_l.mean():.1%} positive)")
    print(f"span:  {tr_f.shape[1]} frames/track, {tr_f.shape[2]} features/frame\n")

    # Size the head from the CACHE, not from TRACK_FEATURE_DIM: an
    # appearance-enabled cache has TRACK_FEATURE_DIM + APPEARANCE_DIM
    # features per frame, and silently constructing an 8-wide input
    # projection against a 16-wide cache would be a shape error at best and
    # a wrong-slice read at worst.
    feature_dim = tr_f.shape[2]
    head = TrackClassHead(
        feature_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        feature_dropout=args.feature_dropout,
    ).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    # Decompose the cached width so the log says WHICH feature sets are in
    # play -- caches are not self-describing beyond their dim, and a run
    # silently training on the wrong cache is easy to miss otherwise.
    extra = feature_dim - TRACK_FEATURE_DIM
    parts = [f"{TRACK_FEATURE_DIM} geometric"]
    if extra == DEPTH_CONF_DIM:
        parts.append(f"{DEPTH_CONF_DIM} depth-conf")
    elif extra == APPEARANCE_DIM:
        parts.append(f"{APPEARANCE_DIM} appearance")
    elif extra == APPEARANCE_DIM + DEPTH_CONF_DIM:
        parts += [f"{APPEARANCE_DIM} appearance", f"{DEPTH_CONF_DIM} depth-conf"]
    elif extra:
        parts.append(f"{extra} extra")
    print(f"TrackClassHead: {n_params:,} parameters  "
          f"(input {feature_dim} = {' + '.join(parts)})\n")

    # Exclude embeddings, biases and LayerNorm gains from weight decay.
    # The previous single-group AdamW decayed pos_embed and cls_token toward
    # zero along with the weight matrices, which does not regularize those
    # parameters so much as slowly erase the positional and summary signal
    # they exist to carry -- they are inputs, not capacity. Standard
    # transformer practice, and it matters more here than usual because
    # raising --weight-decay to combat overfitting would otherwise attack
    # pos_embed hardest.
    decay, no_decay = [], []
    for name, param in head.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name in ("pos_embed", "cls_token"):
            no_decay.append(param)
        else:
            decay.append(param)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
    )
    print(f"optimizer: {sum(p.numel() for p in decay):,} decayed / "
          f"{sum(p.numel() for p in no_decay):,} undecayed parameters")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)

    os.makedirs(args.output_dir, exist_ok=True)
    best_metric, best_step = -1.0, -1
    metric_name = "rho" if regression else "AUROC"
    clipped_steps = 0

    for step in range(args.iters):
        idx = torch.randint(0, len(tr_f), (min(args.batch_size, len(tr_f)),))
        x = tr_f[idx].to(device).permute(1, 0, 2)      # (T, B, F)
        y = (tr_t if regression else tr_l)[idx].to(device)

        logits = head(x)
        # Label smoothing pulls targets toward 0.5. With a noisy judge
        # verdict as ground truth, confident fitting of individual examples
        # is fitting label noise, and smoothing caps how far the head will
        # push any single one.
        if regression:
            # Raw head output, NO sigmoid. The target is a fraction in
            # [0,1], but squashing would saturate gradients exactly at the
            # 0 and 1 endpoints where a good part of the mass sits.
            # Out-of-range predictions are clamped only at report time.
            loss = F.huber_loss(logits, y, delta=args.huber_delta)
        else:
            # Label smoothing pulls targets toward 0.5. With a noisy judge
            # verdict as ground truth, confident fitting of individual
            # examples is fitting label noise, and smoothing caps how far
            # the head will push any single one.
            if args.label_smoothing > 0.0:
                y = y * (1.0 - args.label_smoothing) + 0.5 * args.label_smoothing
            loss = F.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        raw_norm = torch.nn.utils.clip_grad_norm_(head.parameters(), args.grad_clip).item()
        if raw_norm > args.grad_clip:
            clipped_steps += 1
        opt.step(); sched.step()

        if (step + 1) % args.eval_every == 0 or step == 0:
            if regression:
                vl, vmae, vrho, vr2 = evaluate_regression(head, va_f, va_t, device)
                tl, tmae, trho, tr2 = evaluate_regression(
                    head, tr_f[:2000], tr_t[:2000], device)
                print(f"step {step+1:5d}/{args.iters}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"grad {raw_norm:6.3f} (clipped {clipped_steps/(step+1):.0%})  "
                      f"train[loss {tl:.4f} rho {trho:+.3f} r2 {tr2:+.3f}]  "
                      f"VAL[loss {vl:.4f} mae {vmae:.4f} rho {vrho:+.3f} "
                      f"r2 {vr2:+.3f}]", flush=True)
                cur = vrho
            else:
                vl, va, vs, vauc = evaluate(head, va_f, va_l, device)
                tl, ta, ts, tauc = evaluate(head, tr_f[:2000], tr_l[:2000], device)
                print(f"step {step+1:5d}/{args.iters}  lr {sched.get_last_lr()[0]:.2e}  "
                      f"grad {raw_norm:6.3f} (clipped {clipped_steps/(step+1):.0%})  "
                      f"train[loss {tl:.4f} auroc {tauc:.3f} sep {ts:+.3f}]  "
                      f"VAL[loss {vl:.4f} acc {va:.3f} auroc {vauc:.3f} "
                      f"sep {vs:+.3f}]", flush=True)
                cur = vauc
            if not np.isnan(cur) and cur > best_metric:
                best_metric, best_step = cur, step + 1
                ckpt = {"step": step + 1, "feature_dim": feature_dim,
                        "task": args.task,
                        "track_class_head": head.state_dict()}
                if regression:
                    # Recorded so a checkpoint cannot be silently used with the
                    # wrong head: a regression head emits an unbounded scalar,
                    # not a probability, and nothing downstream can tell from
                    # the weights alone.
                    ckpt.update({"val_spearman": vrho, "val_r2": vr2,
                                 "val_mae": vmae,
                                 "target_field": "gt_surface_visibility_fraction"})
                else:
                    ckpt.update({"val_auroc": vauc, "val_separation": vs})
                torch.save(ckpt, os.path.join(args.output_dir,
                                              "track_class_head_best.pt"))

    torch.save({"step": args.iters, "feature_dim": feature_dim,
                "task": args.task,
                "track_class_head": head.state_dict()},
               os.path.join(args.output_dir, "track_class_head_final.pt"))
    print(f"\nBest val {metric_name} {best_metric:.4f} at step {best_step} -> "
          f"{args.output_dir}/track_class_head_best.pt")

    if regression:
        # Report on the BEST checkpoint, not the weights in memory. Those are
        # the final-step weights, which at 72k params were measured at R^2
        # -0.93 -- far worse than the constant predictor -- while the best
        # step scored +0.141. Reporting the final weights would describe a
        # model nobody would deploy.
        best_path = os.path.join(args.output_dir, "track_class_head_best.pt")
        if os.path.isfile(best_path):
            ck = torch.load(best_path, map_location=device, weights_only=False)
            head.load_state_dict(ck["track_class_head"])
            print(f"\n(metrics below are for the BEST checkpoint, step "
                  f"{ck.get('step', '?')} -- not the final-step weights)")
            interpretable_report(head, va_f, va_t, device, tr_t.mean().item())
        else:
            print("\n(no best checkpoint written -- val metric never improved; "
                  "skipping the interpretable report)")
    if regression:
        print("\nREAD IT AGAINST THE RIGHT PROBE. Two probe runs fit a ridge on")
        print("POOLED statistics of these same features, differing only in boxes:")
        print("  GT mask tracks  : rho +0.401, R^2 +0.135   <- a CEILING, not a target")
        print("  discovered boxes: rho +0.254, AUROC 0.634  <- the comparable number")
        print("A cache built by the normal forward pass has DISCOVERED boxes, so")
        print("+0.254 is the bar this run clears or does not. The GT figure used")
        print("ground-truth mask tracks: no phase-1 inference, no matching, no")
        print("fragmentation -- approaching it with discovered boxes is a strong")
        print("result, not a near-miss, and exceeding it would be suspicious.")
        print("Measured 2026-11-24 on 747/831 cached videos: val rho +0.373,")
        print("R^2 +0.126, MAE 0.115 at 11k params -- i.e. the temporal head")
        print("recovered most of the GT-box ceiling from discovered boxes.")
        print("\nR^2 <= 0 means worse than predicting the training mean, whatever rho")
        print("says: rank order can be right while the predictions are miscalibrated.")
        print("Both must move for the head to be useful.")
    else:
        print("\nAUROC 0.5 = chance. If it stays near 0.5 the FEATURES do not carry the")
        print("signal, and no amount of further training or LR tuning will help -- the")
        print("next lever is what goes IN (e.g. adding a narrow projection of the query")
        print("embedding for appearance), not how long this runs.")


if __name__ == "__main__":
    main()

