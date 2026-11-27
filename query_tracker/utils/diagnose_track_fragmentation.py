"""
Diagnostic: is windowed inference FRAGMENTING tracks?

Motivation: overlay videos showed the same physical object detected on one
sampled frame but not an adjacent one, and sometimes drawn in a different
color (= a different track index) across a window boundary. Both are
symptoms of the per-window detections failing to associate into one
persistent track.

Why it matters beyond cosmetics: TrackClassHead scores a WHOLE ASSEMBLED
TRACK. The signal it was designed to read (angular coverage, whether the
back was ever seen, how long the object persisted -- see
track_class_head.py) only exists in a track that actually spans the
object's visible lifetime. If one real object is split into several short
fragments, every fragment is a separate track carrying a truncated
trajectory, so the classifier is starved of its input no matter how well
the head itself is trained. Fragmentation would therefore be a plausible
upstream cause of weak phase-2 results, ahead of head architecture or LR.

What this measures, per video, by replaying the REAL association logic
from visualize.py's _run_windowed_inference (not a reimplementation):

  - windows run, and raw detections kept per window
  - tracks created vs. how many survive min_track_windows
  - association attempts that SUCCEEDED vs. failed, and for the failures,
    the best available IoU -- this is the key number. If failed
    associations cluster just BELOW track_match_iou, the threshold is the
    binding constraint and fragmentation is a tuning problem. If they
    cluster near zero, the boxes genuinely do not agree across windows and
    it is a box-quality problem instead.
  - per-track window span, so "how fragmented" is quantified directly

Usage:
    python -m query_tracker.utils.diagnose_track_fragmentation \
        --test-root-path /path/to/test_root \
        --vggt-checkpoint-path /path/to/vggt.pt \
        --query-tracker-checkpoint /path/to/query_tracker_stepN.pt \
        --num-videos 8 [--seed 0]
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from query_tracker.config import CONFIG
from query_tracker.matcher import box_cxcywh_to_xyxy, generalized_box_iou
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.utils.visualize import _load_gt_boxes
from query_tracker.query_tracker import QueryTracker, load_query_tracker_checkpoint
from vggt_omega.utils.load_fn import load_and_preprocess_images


@torch.no_grad()
def analyze_video(
    model, images, patch_h, patch_w, window_size, window_overlap, keep_threshold,
    nms_iou_threshold, min_box_area, track_match_iou, query_slot_bonus,
    query_slot_min_iou, min_track_windows,
) -> dict:
    """Replays _run_windowed_inference's association loop, recording why each
    association succeeded or failed. Mirrors that function's logic exactly --
    any divergence here would make the numbers meaningless."""
    num_frames = images.shape[0]
    stride = window_size - window_overlap
    if num_frames <= window_size:
        starts = [0]
    else:
        last_start = num_frames - window_size
        starts = list(range(0, last_start + 1, stride))
        if starts[-1] != last_start:
            starts.append(last_start)

    tracks: list[dict] = []
    detections_per_window = []
    # Objectness over EVERY query slot in every window, before
    # keep_threshold. This is what the global threshold is being applied to,
    # so its per-video distribution explains why detection rate varies so
    # much between videos.
    all_objectness = []
    assoc_success_ious = []
    assoc_failed_best_ious = []   # best IoU available when a detection started a NEW track
    new_track_events = 0

    for start in starts:
        window = images[start : start + window_size]
        outputs = model(window, patch_h, patch_w, initial_output_queries=None)
        window_box_logits = outputs["box_logits"][0]
        # (T_window, Q) -> per-query time-average, matching how
        # postprocess.objectness_scores computes what keep_threshold gates on.
        all_objectness.extend(
            window_box_logits[..., 4].sigmoid().mean(dim=0).detach().cpu().tolist()
        )

        local = postprocess_query_predictions(
            window_box_logits, keep_threshold=keep_threshold,
            nms_iou_threshold=nms_iou_threshold, min_box_area=min_box_area,
        )
        local_scores = local["scores"].detach().cpu()
        local_boxes = local["boxes"].detach().cpu()
        local_query_indices = local["query_indices"].detach().cpu()
        frame_ids = list(range(start, start + window.shape[0]))
        detections_per_window.append(len(local_scores))

        candidate_track_ids = [
            tid for tid, tr in enumerate(tracks)
            if any(fid in tr["box_sums"] for fid in frame_ids)
        ]
        ious = np.zeros((len(candidate_track_ids), len(local_scores)), dtype=np.float32)
        slot_agreement = np.zeros_like(ious, dtype=bool)
        for row, tid in enumerate(candidate_track_ids):
            tr = tracks[tid]
            dominant = max(tr["query_slot_counts"], key=tr["query_slot_counts"].get)
            shared = [fid for fid in frame_ids if fid in tr["box_sums"]]
            if not shared:
                continue
            prev = torch.stack([tr["box_sums"][f] / tr["counts"][f] for f in shared])
            prev_xyxy = box_cxcywh_to_xyxy(prev)
            positions = [f - start for f in shared]
            for li in range(len(local_scores)):
                cur = local_boxes[li, positions]
                ious[row, li] = generalized_box_iou(prev_xyxy, cur).diagonal().clamp(min=0).mean().item()
                slot_agreement[row, li] = int(local_query_indices[li]) == dominant

        local_to_track: dict[int, int] = {}
        if ious.size:
            score = ious + query_slot_bonus * slot_agreement.astype(np.float32)
            rows, cols = linear_sum_assignment(-score)
            for r, c in zip(rows.tolist(), cols.tolist()):
                strong = ious[r, c] >= track_match_iou
                slot_ok = slot_agreement[r, c] and ious[r, c] >= query_slot_min_iou
                if strong or slot_ok:
                    local_to_track[c] = candidate_track_ids[r]
                    assoc_success_ious.append(float(ious[r, c]))

        for li in range(len(local_scores)):
            x1, y1, x2, y2 = local_boxes[li].unbind(dim=-1)
            box_cxcywh = torch.stack([(x1+x2)/2, (y1+y2)/2, (x2-x1), (y2-y1)], dim=-1)
            tid = local_to_track.get(li)
            if tid is None:
                # A NEW track is being spawned. Record the best IoU that was
                # on offer: this distinguishes "threshold too strict" from
                # "no candidate resembled this detection at all".
                if ious.size and ious.shape[0] > 0:
                    assoc_failed_best_ious.append(float(ious[:, li].max()))
                else:
                    assoc_failed_best_ious.append(float("nan"))  # no candidates existed
                new_track_events += 1
                tid = len(tracks)
                tracks.append({
                    "box_sums": {}, "counts": {}, "score_sum": 0.0,
                    "score_count": 0, "window_count": 0, "query_slot_counts": {},
                })
            tr = tracks[tid]
            qs = int(local_query_indices[li])
            tr["query_slot_counts"][qs] = tr["query_slot_counts"].get(qs, 0) + 1
            for lfi, fid in enumerate(frame_ids):
                if fid in tr["box_sums"]:
                    tr["box_sums"][fid] += box_cxcywh[lfi]
                    tr["counts"][fid] += 1
                else:
                    tr["box_sums"][fid] = box_cxcywh[lfi].clone()
                    tr["counts"][fid] = 1
            tr["score_sum"] += float(local_scores[li])
            tr["score_count"] += 1
            tr["window_count"] += 1

    required = min(min_track_windows, len(starts))
    surviving = [t for t in tracks if t["window_count"] >= required]
    return {
        "num_windows": len(starts),
        "detections_per_window": detections_per_window,
        "tracks_created": len(tracks),
        "tracks_surviving": len(surviving),
        "new_track_events": new_track_events,
        "assoc_success_ious": assoc_success_ious,
        "assoc_failed_best_ious": assoc_failed_best_ious,
        "objectness": all_objectness,
        "window_counts": sorted((t["window_count"] for t in tracks), reverse=True),
        "surviving_window_counts": sorted((t["window_count"] for t in surviving), reverse=True),
    }


def _summarize(values, label):
    vals = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return f"    {label}: (none)"
    a = np.array(vals)
    return (f"    {label}: n={len(a)}  mean={a.mean():.3f}  "
            f"p25={np.percentile(a,25):.3f}  median={np.median(a):.3f}  p75={np.percentile(a,75):.3f}  max={a.max():.3f}")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-root-path", required=True)
    p.add_argument("--vggt-checkpoint-path", required=True)
    p.add_argument("--query-tracker-checkpoint", required=True)
    p.add_argument("--num-videos", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window-size", type=int, default=CONFIG.data.num_frames)
    p.add_argument("--window-overlap", type=int, default=2)
    p.add_argument("--track-match-iou", type=float, default=0.3)
    p.add_argument("--query-slot-bonus", type=float, default=0.2)
    p.add_argument("--query-slot-min-iou", type=float, default=0.05)
    p.add_argument("--min-track-windows", type=int, default=2)
    p.add_argument("--keep-threshold", type=float, default=CONFIG.eval.keep_threshold)
    p.add_argument("--nms-iou-threshold", type=float, default=CONFIG.eval.nms_iou_threshold)
    p.add_argument("--min-box-area", type=float, default=CONFIG.eval.min_box_area)
    p.add_argument("--image-resolution", type=int, default=CONFIG.data.image_resolution)
    p.add_argument("--resize-mode", default=CONFIG.data.resize_mode)
    p.add_argument("--device", default=CONFIG.eval.device)
    args = p.parse_args()
    nms = None if args.nms_iou_threshold < 0 else args.nms_iou_threshold

    with open(os.path.join(args.test_root_path, "annotations.json")) as f:
        gt = json.load(f)
    picked = random.Random(args.seed).sample(gt["videos"], k=min(args.num_videos, len(gt["videos"])))

    device = torch.device(args.device)
    model = QueryTracker(checkpoint_path=args.vggt_checkpoint_path,
                         patch_size=CONFIG.model.patch_size).to(device)
    load_query_tracker_checkpoint(model, args.query_tracker_checkpoint, device=device)
    model.eval()

    anns_by_video = {}
    for ann in gt["annotations"]:
        anns_by_video.setdefault(ann["video_id"], []).append(ann)

    frames_root = os.path.join(args.test_root_path, "frames")
    all_success, all_failed, all_spans = [], [], []
    tot_created = tot_surviving = 0
    per_video_rows = []

    for v in picked:
        paths = [os.path.join(frames_root, n) for n in v["file_names"]]
        images = load_and_preprocess_images(
            paths, mode=args.resize_mode, image_resolution=args.image_resolution,
            patch_size=CONFIG.model.patch_size,
        ).to(device)
        r = analyze_video(
            model, images, images.shape[-2] // CONFIG.model.patch_size,
            images.shape[-1] // CONFIG.model.patch_size,
            args.window_size, args.window_overlap, args.keep_threshold, nms,
            args.min_box_area, args.track_match_iou, args.query_slot_bonus,
            args.query_slot_min_iou, args.min_track_windows,
        )
        # GT tracks present in this video, counted the same way the
        # dataloader derives them (a track with no box in any frame is not a
        # real target and is excluded, matching ytvis_dataloader.py).
        gt_boxes = _load_gt_boxes(v, anns_by_video.get(v["id"], []))
        if gt_boxes.shape[0] > 0:
            sentinel = np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32)
            present_any = (gt_boxes != sentinel).any(axis=-1).any(axis=-1)
            num_gt = int(present_any.sum())
        else:
            num_gt = 0

        dpw = r["detections_per_window"]
        obj = np.array(r["objectness"])
        print(f"\nvideo_{v['id']}: {len(paths)} frames, {r['num_windows']} windows, "
              f"{num_gt} GT track(s)")
        print(f"    objectness over all query-slots: mean={obj.mean():.3f}  "
              f"median={np.median(obj):.3f}  p90={np.percentile(obj,90):.3f}  "
              f"frac>keep_threshold({args.keep_threshold})={np.mean(obj > args.keep_threshold):.1%}")
        print(f"    detections/window: mean={np.mean(dpw):.2f}  zero-detection windows={sum(1 for d in dpw if d==0)}/{len(dpw)}")
        print(f"    tracks created={r['tracks_created']}  surviving(min_track_windows={args.min_track_windows})={r['tracks_surviving']}")
        print(f"    track window-spans (all): {r['window_counts'][:12]}")
        print(f"    track window-spans (surviving): {r['surviving_window_counts'][:12]}")
        print(_summarize(r["assoc_success_ious"], "IoU when association SUCCEEDED"))
        print(_summarize(r["assoc_failed_best_ious"], "best IoU when a NEW track was spawned"))
        all_success += r["assoc_success_ious"]
        all_failed += r["assoc_failed_best_ious"]
        all_spans += r["window_counts"]
        tot_created += r["tracks_created"]
        tot_surviving += r["tracks_surviving"]
        per_video_rows.append((v["id"], num_gt, r["tracks_surviving"],
                               float(np.mean(dpw)), float(obj.mean())))

    print("\n" + "=" * 72)
    print("AGGREGATE")
    print(f"  tracks created={tot_created}  surviving={tot_surviving}  "
          f"discarded by min_track_windows={tot_created - tot_surviving} "
          f"({(tot_created-tot_surviving)/max(tot_created,1):.1%})")
    print(_summarize(all_success, "IoU when association SUCCEEDED"))
    print(_summarize(all_failed, "best IoU when a NEW track was spawned"))
    if all_spans:
        a = np.array(all_spans)
        print(f"    track window-span: mean={a.mean():.2f}  median={np.median(a):.1f}  "
              f"frac spanning only 1 window={np.mean(a == 1):.1%}")

    if per_video_rows:
        print("\n  GT vs FOUND (the over/under-detection question):")
        print(f"    {'video':>8}  {'GT':>4}  {'found':>5}  {'ratio':>6}  {'det/win':>8}  {'objness':>8}")
        for vid, ngt, nfound, dmean, omean in per_video_rows:
            ratio = (nfound / ngt) if ngt else float("inf")
            flag = ""
            if ngt and nfound > 2 * ngt:
                flag = "  <- OVER-detecting"
            elif ngt and nfound < 0.5 * ngt:
                flag = "  <- UNDER-detecting"
            rs = f"{ratio:6.2f}" if ngt else "   inf"
            print(f"    {vid:>8}  {ngt:>4}  {nfound:>5}  {rs}  {dmean:>8.2f}  {omean:>8.3f}{flag}")
        gts = np.array([r[1] for r in per_video_rows], dtype=float)
        founds = np.array([r[2] for r in per_video_rows], dtype=float)
        objs = np.array([r[4] for r in per_video_rows])
        if len(objs) > 2 and objs.std() > 0 and founds.std() > 0:
            corr = float(np.corrcoef(objs, founds)[0, 1])
            print(f"\n    corr(mean objectness, tracks found) = {corr:+.3f}")
            print("      (a strong positive correlation means the GLOBAL keep_threshold is")
            print("       the problem: detection rate tracks each video's objectness level")
            print("       rather than its actual object count)")
        if gts.sum() > 0:
            print(f"    total GT={int(gts.sum())}  total found={int(founds.sum())}  "
                  f"overall ratio={founds.sum()/gts.sum():.2f}")

    near = [v for v in all_failed if not np.isnan(v) and 0.0 < v < args.track_match_iou]
    if near:
        n = np.array(near)
        print(f"\n  NEAR-MISSES: {len(n)} new-track spawns had a candidate with "
              f"0 < IoU < track_match_iou({args.track_match_iou})")
        print(f"    their IoUs: mean={n.mean():.3f} median={np.median(n):.3f} max={n.max():.3f}")
        print(f"    => raising recall by LOWERING --track-match-iou toward "
              f"~{np.percentile(n, 75):.2f} would merge most of these")
    else:
        print("\n  No near-misses: failed associations had ~0 IoU, so the threshold is "
              "NOT the binding constraint -- predicted boxes genuinely disagree across "
              "windows (a box-quality problem, not a tuning one).")


if __name__ == "__main__":
    main()

