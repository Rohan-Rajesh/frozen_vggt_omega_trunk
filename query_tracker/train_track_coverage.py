"""
Train TrackCoverageHead: causal per-frame cumulative surface-coverage
regression on a frozen VGGT-Omega track cache.

Sibling of train_track_class.py, which trains the clip-level head. That
script keeps working unchanged against the same caches; this one reads the
extra "targets_per_frame" key that temp/attach_per_frame_targets.py writes.

WHAT CHANGED AND WHY
-----------------------------------------------------------------------
train_track_class.py --task regression supervises ONE scalar per track:
gt_surface_visibility_fraction, the fraction of surface sample points seen
in at least one frame. Two runs plateaued there:

    11k head (h32/L1)   best val rho +0.373 @ step 1200, R^2 +0.126
    72k head (h64/L2)   best val rho +0.406 @ step  600, R^2 +0.141,
                        then collapsed to R^2 -0.93 by step 3000

~1800 scalars is not much supervision, and the 72k run overfitting by step
600 is what a sample-size ceiling looks like. The per-frame label folder
(see temp/attach_per_frame_targets.py for the join) supplies the whole
cumulative curve instead of its endpoint, measured on exactly the frames
the cache sampled.

Measured on 175 exact-status objects over 80 train videos
(temp/measure_per_frame_labels.py):
  - subsample gap  mean 0.0038 (2.4% of the label's std) -- the 64-frame
    sample sees essentially everything the full 300-600 frames do, so the
    dense endpoint and the old scalar agree
  - saturation     ~24.5 of 64 positions carry a nonzero increment, so the
    honest supervision multiplier is ~24x, not 64x
  - length confound  spearman(total, n_frames) = +0.138, too weak to be
    what the existing rho +0.40 is exploiting

TWO POPULATIONS, TWO LOSSES
-----------------------------------------------------------------------
Only status == "exact" tracks have a trustworthy per-frame curve. On the
real 747-video cache the attach pass resolved:

    exact           898   dense per-frame Huber on all T positions
    asset_missing   344   endpoint-only Huber on y_hat[:, -1]
    total_only       45   endpoint-only (final value right, curve "slightly
                          early in places" -- not usable densely)
    mismatch         51   DROPPED entirely (pf_drop): the total itself is
                          only an upper bound, train p90 abs diff 0.187
    no geom row     442   scalar only, where one resolved

Both losses flow through the same cumsum, so endpoint-only tracks still
train every increment. They are averaged PER TRACK before being combined,
or 898 tracks x ~24 positions would drown out 389 single-value tracks and
the endpoint population would contribute almost nothing.

WHY THE FINAL POSITION IS WHAT GETS REPORTED
-----------------------------------------------------------------------
Metrics are reported at y_hat[:, -1] against the dense endpoint, because
that is the quantity directly comparable to the +0.406 the clip-level head
reached. Per-position metrics are also printed, since a model can score
well at the endpoint while getting the curve's shape wrong -- and the shape
is the part that is new here.
"""

import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from query_tracker.config import CONFIG
from query_tracker.track_class_head import (
    APPEARANCE_DIM,
    TRACK_FEATURE_DIM,
    TrackCoverageHead,
)
# Reused rather than re-implemented: _spearman was validated exact against
# scipy.stats.spearmanr to 1.1e-16, and _average_precision carries a
# tie-collapsing fix (a score cutoff cannot split tied scores, so
# precision/recall are only defined at the last index of each tied run).
from query_tracker.train_track_class import (
    _auroc,
    _average_precision,
    _spearman,
    split_by_video,
)


def load_cache_per_frame(cache_dir: str):
    """Returns (features, targets_pf, targets_scalar, video_ids, pf_status,
    drop), with features (N, T, F) and targets_pf (N, T) float32 carrying
    NaN rows where no dense target resolved.

    Splitting is BY VIDEO (see split_by_video): tracks from one video share
    a scene, lighting and camera path, so a random track split would put
    near-duplicates on both sides and report an optimistic validation
    number.
    """
    feats, tpf, tsc, vids, status, drop = [], [], [], [], [], []
    files = sorted(f for f in os.listdir(cache_dir) if f.endswith(".pt"))
    if not files:
        raise FileNotFoundError(f"No .pt files in {cache_dir}")
    n_no_pf = 0
    for fn in files:
        d = torch.load(os.path.join(cache_dir, fn), map_location="cpu",
                       weights_only=False)
        f = d["features"]                       # (T, K, F)
        if f.shape[1] == 0:
            continue
        k, t = f.shape[1], f.shape[0]
        feats.append(f.permute(1, 0, 2))        # (K, T, F)

        pf = d.get("targets_per_frame")
        if pf is None:
            # Cache that predates the attach pass. All-NaN rather than
            # absent so shapes line up and the guard below can report
            # "0 of N tracks" instead of raising KeyError.
            n_no_pf += 1
            pf = torch.full((k, t), float("nan"))
        tpf.append(pf.float())

        sc = d.get("targets")
        tsc.append(sc.float() if sc is not None
                   else torch.full((k,), float("nan")))

        st = d.get("pf_status")
        status.extend(st if st is not None else [None] * k)
        dp = d.get("pf_drop")
        drop.append(dp.bool() if dp is not None
                    else torch.zeros(k, dtype=torch.bool))
        vids.extend([d["video_id"]] * k)

    if not feats:
        raise ValueError(f"{cache_dir} contained no tracks")
    if n_no_pf:
        print(f"note: {n_no_pf} cache file(s) had no targets_per_frame key "
              f"-- run temp/attach_per_frame_targets.py over {cache_dir}")
    return (torch.cat(feats), torch.cat(tpf).float(), torch.cat(tsc).float(),
            np.array(vids), np.array(status, dtype=object), torch.cat(drop))


def masked_huber(pred, target, delta: float):
    """Per-track-mean Huber over finite target positions, then mean over
    tracks. Returns (loss, n_tracks_contributing).

    Averaging PER TRACK first is the point. A dense track contributes ~24
    informative positions and an endpoint-only track exactly one, so a
    flat mean over all positions would weight the dense population ~24x
    and the endpoint tracks would barely train. Per-track means give every
    track one vote regardless of how many positions it supplies.

    NaN handling is explicit rather than incidental: NaN in a Huber loss
    poisons every gradient in the batch, not just its own row, so targets
    are masked to finite entries BEFORE the loss rather than filtered
    after.
    """
    finite = torch.isfinite(target)
    per_track_n = finite.sum(dim=1) if target.dim() == 2 else finite.long()
    has_any = per_track_n > 0
    if not bool(has_any.any()):
        return pred.new_zeros(()), 0

    safe_t = torch.where(finite, target, torch.zeros_like(target))
    elem = F.huber_loss(pred, safe_t, delta=delta, reduction="none")
    elem = elem * finite.to(elem.dtype)
    if elem.dim() == 2:
        per_track = elem.sum(dim=1) / per_track_n.clamp(min=1).to(elem.dtype)
    else:
        per_track = elem
    return per_track[has_any].mean(), int(has_any.sum())


def to_increments(y: torch.Tensor) -> torch.Tensor:
    """(N, T) cumulative values -> (N, T) increments, with column 0 kept as
    the LEVEL y_0 rather than a difference from nothing.

    Column 0 being a level is deliberate, not an edge case: y_0 is the
    frame-0 coverage, which is typically the single largest value in the
    whole curve (median object has 50% of its final coverage at frame 0,
    measured over 175 exact-status objects). TrackCoverageHead mirrors
    this -- its frame-0 output is an unconstrained base and softplus
    increments run from frame 1 -- so supervising column 0 as a level
    matches what the head actually parameterises.

    NaN propagates: a NaN at t makes the increment at t and t+1 NaN, which
    masked_huber then excludes. That is the correct behaviour -- an
    increment spanning a missing value is not measurable -- and it is why
    this returns raw differences rather than filling gaps.
    """
    return torch.cat([y[:, :1], y[:, 1:] - y[:, :-1]], dim=1)


@torch.no_grad()
def prediction_spread(head, feats, device, batch=256) -> dict:
    """Per-position standard deviation of predictions ACROSS tracks.

    The diagnostic for the failure the first run showed: curve MAE fell
    0.895 -> 0.114 while endpoint rho stayed flat at ~0.17 and endpoint
    MAE landed within 0.4% of the constant predictor. That pattern is what
    a model looks like when it has learned the population's AVERAGE curve
    -- a function of position alone -- and nothing object-specific.

    If that is what happened, predictions at a given position are nearly
    identical across tracks, so this std is near zero. A substantial std
    means the model IS differentiating objects (and the problem is
    calibration or features, not the loss). Reported against the targets'
    own per-position std so the two are comparable.
    """
    head.eval()
    preds = []
    for i in range(0, feats.shape[0], batch):
        x = feats[i:i + batch].to(device).permute(1, 0, 2)
        preds.append(head(x).cpu())
    if not preds:
        return {}
    p = torch.cat(preds)                       # (N, T)
    if p.shape[0] < 2:
        return {}
    return {"pred_std": p.std(dim=0), "pred_mean": p.mean(dim=0)}


@torch.no_grad()
def evaluate_coverage(head, feats, tpf, tsc, device, delta: float, batch=256):
    """Returns a dict of validation metrics.

    Endpoint metrics use the DENSE endpoint where available and fall back
    to the scalar otherwise, so the reported rho is comparable to
    train_track_class.py's +0.406 on the same population.
    """
    head.eval()
    preds = []
    for i in range(0, feats.shape[0], batch):
        x = feats[i:i + batch].to(device).permute(1, 0, 2)  # (T, n, F)
        preds.append(head(x).cpu())                          # (n, T)
    p = torch.cat(preds) if preds else torch.zeros((0, feats.shape[1]))

    out = {}
    dense_loss, n_dense = masked_huber(p, tpf, delta)
    out["dense_loss"] = float(dense_loss)
    out["n_dense"] = n_dense

    # Endpoint: dense last column where finite, else the clip scalar.
    endpoint = tpf[:, -1].clone()
    fallback = ~torch.isfinite(endpoint)
    endpoint[fallback] = tsc[fallback]
    ok = torch.isfinite(endpoint)
    out["n_endpoint"] = int(ok.sum())
    if int(ok.sum()) >= 3:
        pe, te = p[ok, -1], endpoint[ok]
        out["mae"] = float((pe - te).abs().mean())
        out["rho"] = _spearman(pe, te)
        var = te.var(unbiased=False)
        out["r2"] = (float(1.0 - ((pe - te) ** 2).mean() / var)
                     if float(var) > 1e-12 else float("nan"))
    else:
        out["mae"] = out["rho"] = out["r2"] = float("nan")

    # Per-position error on the dense population only: a model can be
    # right at the endpoint and wrong about the curve's shape, and the
    # shape is what the per-frame formulation adds.
    dense_rows = torch.isfinite(tpf).any(dim=1)
    if bool(dense_rows.any()):
        pd_, td_ = p[dense_rows], tpf[dense_rows]
        fin = torch.isfinite(td_)
        err = (pd_ - torch.where(fin, td_, pd_)).abs()
        out["curve_mae"] = float((err * fin).sum() / fin.sum().clamp(min=1))
        # Early vs late: is the model only good once most coverage is in?
        third = max(1, td_.shape[1] // 3)
        for name, sl in (("early", slice(0, third)),
                         ("late", slice(-third, None))):
            fs = fin[:, sl]
            if bool(fs.any()):
                e = (pd_[:, sl] - torch.where(fs, td_[:, sl], pd_[:, sl])).abs()
                out[f"curve_mae_{name}"] = float((e * fs).sum() / fs.sum())
    return out


def report(head, feats, tpf, tsc, device, train_mean, delta,
           thresholds=(0.3, 0.5, 0.7)):
    """Interpretable metrics at the final position.

    CAUTION ON THE THRESHOLDS. tau thresholds SURFACE COVERAGE, not the
    pipeline's reconstructability verdict. Those are different labels:
    ~1226 objects the pipeline rejected still carry a measured surface
    fraction, so "coverage >= 0.5" is not "judge_accepted". The
    classification run's 0.683 AUROC is a different quantity and the two
    numbers are not comparable.
    """
    head.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, feats.shape[0], 256):
            x = feats[i:i + 256].to(device).permute(1, 0, 2)
            preds.append(head(x).cpu())
        p = torch.cat(preds)[:, -1] if preds else torch.zeros((0,))

    endpoint = tpf[:, -1].clone()
    fb = ~torch.isfinite(endpoint)
    endpoint[fb] = tsc[fb]
    ok = torch.isfinite(endpoint)
    p, y = p[ok], endpoint[ok]
    if p.numel() < 3:
        print("\n(too few finite targets to report)")
        return

    base = (y - train_mean).abs().mean()
    print(f"\n{'='*66}\nERROR IN TARGET UNITS  (n={p.numel()})\n{'='*66}")
    print(f"  MAE            {float((p-y).abs().mean()):.4f}   "
          f"baseline {float(base):.4f}  "
          f"({100*(1-float((p-y).abs().mean())/float(base)):+.1f}%)")
    print(f"  median AE      {float((p-y).abs().median()):.4f}")
    print(f"  RMSE           {float(((p-y)**2).mean().sqrt()):.4f}")
    for tol in (0.05, 0.10, 0.20):
        print(f"  within {tol:.2f}    {100*float(((p-y).abs()<=tol).float().mean()):.1f}%")

    print(f"\n{'='*66}\nTHRESHOLD AUROC / AP\n{'='*66}")
    print("  tau thresholds the TRUTH; the model score stays continuous,")
    print("  so AUROC sweeps every score cutoff internally. This suits a")
    print("  head that ranks better than it calibrates.")
    for tau in thresholds:
        pos = y >= tau
        npos, nneg = int(pos.sum()), int((~pos).sum())
        if npos < 2 or nneg < 2:
            print(f"  tau={tau:.2f}  SKIPPED (pos {npos} / neg {nneg})")
            continue
        flag = "   UNSTABLE (small class)" if min(npos, nneg) < 40 else ""
        print(f"  tau={tau:.2f}  AUROC {_auroc(p, pos):.3f}  "
              f"AP {_average_precision(p, pos):.3f}  "
              f"(pos {npos} / neg {nneg}){flag}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=32,
                   help="tracks per step (each supplies up to T positions)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.08)
    p.add_argument("--huber-delta", type=float, default=0.1,
                   help="for LEVEL-space terms (the endpoint), in target "
                        "units (coverage fraction), not logits")
    p.add_argument("--huber-delta-inc", type=float, default=0.02,
                   help="for the INCREMENT-space term. Must be much smaller "
                        "than --huber-delta: levels have std 0.162 while an "
                        "increment is ~0.455/24 ~ 0.02, so reusing 0.1 here "
                        "puts every increment error deep in Huber's "
                        "quadratic region and the robustness does nothing.")
    p.add_argument("--increment-weight", type=float, default=1.0,
                   help="weight on the increment-space term. 0.0 disables "
                        "it, leaving a pure endpoint model -- a useful "
                        "control, since it should roughly reproduce the "
                        "clip-level head's +0.406 with this architecture. "
                        "If it does NOT, the causal architecture is the "
                        "problem rather than the loss.")
    p.add_argument("--endpoint-term-weight", type=float, default=1.0,
                   help="weight on the explicit final-position term for "
                        "DENSE tracks. Distinct from --endpoint-weight, "
                        "which weights the endpoint-only POPULATION.")
    p.add_argument("--range-weight", type=float, default=1.0,
                   help="weight on a one-sided hinge penalising predictions "
                        "outside [0, 1]. Needed because increment-space "
                        "supervision constrains differences, not absolute "
                        "values: without it the synthetic check settled at "
                        "pred_mean -0.56 at frame 0. Zero inside the valid "
                        "range, so it is silent once predictions are sane.")
    p.add_argument("--level-weight", type=float, default=0.0,
                   help="weight on the original flat level-space mean over "
                        "all positions. Default 0: it is what collapsed the "
                        "first run to the population-average curve. Set 1.0 "
                        "with --increment-weight 0 --endpoint-term-weight 0 "
                        "to reproduce that run exactly.")
    p.add_argument("--hidden-dim", type=int, default=48)
    p.add_argument("--num-layers", type=int, default=1)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--feature-dropout", type=float, default=0.0)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--endpoint-weight", type=float, default=1.0,
                   help="weight on the endpoint-only population's loss "
                        "relative to the dense population's. Both are "
                        "already per-track means, so 1.0 gives every track "
                        "one vote; raise it only to deliberately favour the "
                        "tracks with no curve.")
    p.add_argument("--dense-only", action="store_true",
                   help="train on status==exact tracks alone, ignoring the "
                        "endpoint-only population. Useful as an ablation: if "
                        "this matches the mixed run, the ~389 endpoint tracks "
                        "are contributing nothing.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    feats, tpf, tsc, vids, status, drop = load_cache_per_frame(args.cache_dir)
    n_all, T, F_dim = feats.shape
    print(f"cache: {n_all} tracks, {T} frames, {F_dim} features")

    # mismatch rows: the total itself is only an upper bound (train p90 abs
    # diff 0.187, 27.6% over 0.05), so neither the curve nor the scalar is
    # trustworthy. Dropped before anything else.
    if bool(drop.any()):
        keep = ~drop
        print(f"dropping {int(drop.sum())} track(s) marked pf_drop "
              f"(status=mismatch: the scalar is an upper bound too)")
        feats, tpf, tsc = feats[keep], tpf[keep], tsc[keep]
        vids, status = vids[keep.numpy()], status[keep.numpy()]

    has_dense = torch.isfinite(tpf).any(dim=1)
    endpoint_any = torch.isfinite(tpf[:, -1]) | torch.isfinite(tsc)
    if args.dense_only:
        usable = has_dense
        print("--dense-only: ignoring the endpoint-only population")
    else:
        usable = has_dense | endpoint_any
    n_drop = int((~usable).sum())
    if n_drop:
        print(f"dropping {n_drop} track(s) with no usable target at all")
        feats, tpf, tsc = feats[usable], tpf[usable], tsc[usable]
        vids, status = vids[usable.numpy()], status[usable.numpy()]
        has_dense = torch.isfinite(tpf).any(dim=1)

    if feats.shape[0] == 0:
        raise SystemExit(
            "ERROR: no track has a usable target. Run "
            "temp/attach_per_frame_targets.py over this cache first, and "
            "check its dry-run report for a nonzero 'dense targets' count.")
    n_dense_total = int(has_dense.sum())
    print(f"usable: {feats.shape[0]} tracks -- {n_dense_total} dense "
          f"(status exact), {feats.shape[0]-n_dense_total} endpoint-only")
    if n_dense_total == 0:
        raise SystemExit(
            "ERROR: zero tracks carry a per-frame curve, so this trainer has "
            "nothing the clip-level trainer could not do. Either the attach "
            "pass has not run on this cache, or it resolved no exact-status "
            "rows -- check its report.")

    expected = TRACK_FEATURE_DIM
    if F_dim not in (TRACK_FEATURE_DIM, TRACK_FEATURE_DIM + APPEARANCE_DIM,
                     TRACK_FEATURE_DIM + APPEARANCE_DIM + 4):
        print(f"warning: feature_dim {F_dim} is not one of the known cache "
              f"layouts ({TRACK_FEATURE_DIM}, "
              f"{TRACK_FEATURE_DIM+APPEARANCE_DIM}, "
              f"{TRACK_FEATURE_DIM+APPEARANCE_DIM+4}) -- proceeding anyway")

    tr_m, va_m = split_by_video(vids, args.val_frac, args.seed)
    tr_f, va_f = feats[tr_m], feats[va_m]
    tr_pf, va_pf = tpf[tr_m], tpf[va_m]
    tr_sc, va_sc = tsc[tr_m], tsc[va_m]
    print(f"split by video: {tr_f.shape[0]} train / {va_f.shape[0]} val "
          f"({len(np.unique(vids[tr_m]))}/{len(np.unique(vids[va_m]))} videos)")
    if va_f.shape[0] < 150:
        print(f"CAUTION: {va_f.shape[0]} val tracks gives Spearman a standard "
              f"error around +/-{1.0/max(1,va_f.shape[0]-1)**0.5:.2f}. Do not "
              f"pick between configs on a gap smaller than that.")

    # Baseline: the constant predictor at the train endpoint mean. R^2 is 0
    # for it by construction, which is why R^2 and this MAE are reported
    # together -- R^2 alone cannot distinguish "no better than constant"
    # from "no signal in the features".
    tr_end = tr_pf[:, -1].clone()
    fb = ~torch.isfinite(tr_end)
    tr_end[fb] = tr_sc[fb]
    train_mean = float(tr_end[torch.isfinite(tr_end)].mean())
    va_end = va_pf[:, -1].clone()
    fb_v = ~torch.isfinite(va_end)
    va_end[fb_v] = va_sc[fb_v]
    ok_v = torch.isfinite(va_end)
    base_mae = float((va_end[ok_v] - train_mean).abs().mean())
    print(f"baseline: constant predictor at train mean {train_mean:.4f} "
          f"-> val MAE {base_mae:.4f}")

    head = TrackCoverageHead(
        feature_dim=F_dim, hidden_dim=args.hidden_dim,
        num_layers=args.num_layers, num_heads=args.num_heads, max_frames=T,
        dropout=args.dropout, feature_dropout=args.feature_dropout,
    ).to(device)
    n_param = sum(p_.numel() for p_ in head.parameters())
    print(f"head: {n_param} parameters "
          f"(h{args.hidden_dim}/L{args.num_layers}/{args.num_heads}h)")

    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)

    tr_dense = torch.isfinite(tr_pf).any(dim=1)
    dense_idx = torch.nonzero(tr_dense).squeeze(-1)
    endp_idx = torch.nonzero(~tr_dense).squeeze(-1)
    print(f"train pools: {len(dense_idx)} dense, {len(endp_idx)} endpoint-only\n")

    best_rho, best_step = -2.0, -1
    best_path = os.path.join(args.output_dir, "track_coverage_head_best.pt")
    g = torch.Generator().manual_seed(args.seed)

    for step in range(1, args.iters + 1):
        head.train()
        # Sample both pools every step so the endpoint population is never
        # starved by a run of dense-only batches.
        n_d = min(len(dense_idx), args.batch_size)
        sel_d = dense_idx[torch.randperm(len(dense_idx), generator=g)[:n_d]] \
            if n_d else dense_idx[:0]
        n_e = min(len(endp_idx), max(1, args.batch_size // 4)) if len(endp_idx) else 0
        sel_e = endp_idx[torch.randperm(len(endp_idx), generator=g)[:n_e]] \
            if n_e else endp_idx[:0]

        loss = torch.zeros((), device=device)
        parts = []
        if len(sel_d):
            x = tr_f[sel_d].to(device).permute(1, 0, 2)
            pred = head(x)                                    # (n, T)
            tgt_d = tr_pf[sel_d].to(device)

            # (A) INCREMENT-SPACE supervision, replacing the flat
            # level-space mean over all 64 positions.
            #
            # WHY. The first run collapsed to the population's average
            # curve: curve MAE fell 0.895 -> 0.114 while endpoint rho
            # stayed flat at ~0.17 and endpoint MAE came within 0.4% of
            # the constant predictor. A flat level-space mean invites
            # that. The curve saturates (median object reaches 90% of
            # final coverage by position 0.41), so ~60 of 64 positions sit
            # on a plateau where y_t ~ y_{t-1} and "copy the previous
            # value" is nearly correct while carrying no information about
            # WHICH object ends up high. ~95% of the loss rewarded that.
            #
            # In increment space the plateau target is 0, so a
            # constant-rate ramp -- the behaviour cumsum makes free -- is
            # wrong at every plateau position. No position-indexed
            # constant scores well, because what is left to predict (where
            # the rises are, how big) is object-specific by construction.
            if args.increment_weight > 0.0:
                l_i, _ = masked_huber(to_increments(pred), to_increments(tgt_d),
                                      args.huber_delta_inc)
                loss = loss + args.increment_weight * l_i
                parts.append(f"inc {float(l_i.detach()):.4f}")

            # (B) An EXPLICIT endpoint term for dense tracks too. Before,
            # only the endpoint-only population got direct pressure on the
            # final value, so for a dense track the endpoint was 1 of 64
            # equal terms -- while the clip-level head that reached +0.406
            # optimised exactly this quantity and nothing else. It also
            # anchors the cumsum: increment errors compound along it, so
            # y_hat_T can drift badly even when every increment is close.
            if args.endpoint_term_weight > 0.0:
                l_de, n_de = masked_huber(pred[:, -1], tgt_d[:, -1],
                                          args.huber_delta)
                if n_de:
                    loss = loss + args.endpoint_term_weight * l_de
                    parts.append(f"dense_end {float(l_de.detach()):.4f}")

            # (B2) RANGE PENALTY. Increment-space supervision constrains
            # DIFFERENCES, not absolute values, so nothing in (A) stops
            # the whole curve sliding off. Observed on the synthetic
            # check: with (A)+(B) alone the head settled at pred_mean
            # -0.56 at position 0 -- strongly negative coverage, which is
            # impossible -- and recovered only by the endpoint, where (B)
            # anchors it. The endpoint term pins one point; this pins the
            # rest.
            #
            # One-sided and zero inside [0, 1]: a hinge, not a clamp, so
            # it is silent wherever predictions are already valid and
            # never competes with the data terms there. A clamp would
            # instead kill the gradient exactly where the model is most
            # wrong.
            if args.range_weight > 0.0:
                below = torch.clamp(-pred, min=0.0)
                above = torch.clamp(pred - 1.0, min=0.0)
                l_r = (below + above).pow(2).mean()
                if float(l_r.detach()) > 0.0:
                    loss = loss + args.range_weight * l_r
                    parts.append(f"range {float(l_r.detach()):.4f}")

            # (C) The original flat level-space term, now OFF by default.
            # Kept behind a flag so the first run's configuration stays
            # reproducible rather than being silently deleted.
            if args.level_weight > 0.0:
                l_d, _ = masked_huber(pred, tgt_d, args.huber_delta)
                loss = loss + args.level_weight * l_d
                parts.append(f"level {float(l_d.detach()):.4f}")
        if len(sel_e):
            x = tr_f[sel_e].to(device).permute(1, 0, 2)
            pred = head(x)[:, -1]                             # (n,) endpoint only
            tgt = tr_pf[sel_e, -1].clone()
            fbe = ~torch.isfinite(tgt)
            tgt[fbe] = tr_sc[sel_e][fbe]
            l_e, n_e_used = masked_huber(pred, tgt.to(device), args.huber_delta)
            if n_e_used:
                loss = loss + args.endpoint_weight * l_e
                parts.append(f"endpoint {float(l_e.detach()):.4f}")

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % args.eval_every == 0 or step == args.iters:
            m = evaluate_coverage(head, va_f, va_pf, va_sc, device, args.huber_delta)
            extra = ""
            if "curve_mae_early" in m:
                extra = (f" curve {m['curve_mae']:.4f}"
                         f" (early {m['curve_mae_early']:.4f}"
                         f" late {m['curve_mae_late']:.4f})")
            print(f"step {step:5d}  train {float(loss.detach()):.4f} [{', '.join(parts)}]"
                  f"  val rho {m['rho']:+.4f}  R2 {m['r2']:+.4f}"
                  f"  MAE {m['mae']:.4f}{extra}")
            if m["rho"] == m["rho"] and m["rho"] > best_rho:
                best_rho, best_step = m["rho"], step
                torch.save({"track_coverage_head": head.state_dict(),
                            "step": step, "val_rho": m["rho"],
                            "feature_dim": F_dim, "max_frames": T,
                            "hidden_dim": args.hidden_dim,
                            "num_layers": args.num_layers,
                            "num_heads": args.num_heads,
                            "args": vars(args)}, best_path)

    print(f"\nBest val rho {best_rho:+.4f} at step {best_step}")

    # Report on the BEST checkpoint, not the final weights. The 72k
    # clip-level run peaked at step 600 and fell to R^2 -0.93 by 3000, so
    # final-step weights can be far worse than what training actually found.
    if os.path.isfile(best_path):
        ck = torch.load(best_path, map_location=device, weights_only=False)
        head.load_state_dict(ck["track_coverage_head"])
        print(f"(metrics below are the BEST checkpoint, step {ck.get('step','?')} "
              f"-- not the final-step weights)")
    report(head, va_f, va_pf, va_sc, device, train_mean, args.huber_delta)

    # COLLAPSE DIAGNOSTIC. Distinguishes "learned the population's average
    # curve" from "differentiates objects but calibrates badly" -- two
    # failures that look similar in rho/MAE but need opposite fixes (loss
    # reweighting vs more capacity or better features).
    sp = prediction_spread(head, va_f, device)
    if sp:
        ps, pm = sp["pred_std"], sp["pred_mean"]
        ts = torch.where(torch.isfinite(va_pf), va_pf,
                         torch.full_like(va_pf, float("nan")))
        tstd = torch.tensor([
            (col[torch.isfinite(col)].std() if int(torch.isfinite(col).sum()) > 1
             else torch.tensor(float("nan")))
            for col in ts.T])
        print(f"\n{'='*66}\nCOLLAPSE CHECK: spread of predictions ACROSS tracks\n{'='*66}")
        print("  A model that learned only a function of POSITION predicts")
        print("  nearly the same value for every track at a given position,")
        print("  so pred_std << target_std. Comparable spreads mean the model")
        print("  is differentiating objects (and the issue lies elsewhere).")
        T_ = ps.shape[0]
        for name, i in (("first", 0), ("quarter", T_ // 4),
                        ("mid", T_ // 2), ("last", T_ - 1)):
            t_i = float(tstd[i]) if tstd[i] == tstd[i] else float("nan")
            ratio = (float(ps[i]) / t_i) if t_i and t_i == t_i else float("nan")
            print(f"  pos {name:<8} ({i:3d})  pred_std {float(ps[i]):.4f}  "
                  f"target_std {t_i:.4f}  ratio {ratio:.2f}  "
                  f"pred_mean {float(pm[i]):.4f}")
        fin = tstd[tstd == tstd]
        if len(fin):
            overall = float(ps.mean()) / float(fin.mean()) if float(fin.mean()) else float("nan")
            print(f"  mean ratio over all positions: {overall:.2f}")
            if overall < 0.25:
                print("  VERDICT: COLLAPSED to a position-indexed average. The model")
                print("           is barely distinguishing tracks -- reweight the loss")
                print("           (--increment-weight / --endpoint-term-weight) rather")
                print("           than adding capacity.")
            elif overall < 0.6:
                print("  VERDICT: partial collapse -- some object-specific signal, but")
                print("           much less spread than the targets have.")
            else:
                print("  VERDICT: not collapsed. The model differentiates objects, so a")
                print("           weak rho points at features or calibration, not at")
                print("           this loss.")

    print(f"\n{'='*66}\nREADING THE RESULT\n{'='*66}")
    print("Comparable numbers from the clip-level scalar head on this cache:")
    print("  pooled ridge, GT boxes,     all features   rho +0.401  R2 +0.135")
    print("  pooled ridge, discovered,   all features   rho +0.254  AUROC 0.634")
    print("  TrackClassHead 11k (h32/L1)                rho +0.373  R2 +0.126")
    print("  TrackClassHead 72k (h64/L2)                rho +0.406  R2 +0.141")
    print("The +0.401 row used GROUND-TRUTH boxes with no phase-1 inference,")
    print("no matching and no fragmentation -- a CEILING, not a target. The")
    print("bar for a discovered-box run is +0.254; the two TrackClassHead")
    print("rows already clear it.")
    print("\nWhat this head should be judged on, beyond matching +0.406:")
    print("  - curve MAE early vs late: endpoint parity with a BETTER curve")
    print("    is the gain, since the increments are the new supervision")
    print("  - whether the peak arrives later than step 600 and holds; the")
    print("    72k scalar run overfit almost immediately, and ~24x more")
    print("    supervised values per track is the direct remedy")


if __name__ == "__main__":
    main()

