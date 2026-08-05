"""
AP/IoU evaluation for QueryTracker, using YTVOSeval (videomt_ytvisoeval.py --
VidEoMT's own AP computation engine, no detectron2 dependency). Ports the
COCO-result-dict construction from detectron2's ytvis_eval.py
(instances_to_coco_json_video) without the DatasetEvaluator/distributed-comm
wrapper around it, since training here is single-process gradient
accumulation (see train.py), not a detectron2 trainer.

Pipeline: QueryTracker predicts per video -> postprocess_query_predictions
resolves query logits to scored per-instance detections -> detections are
encoded as COCO-format result dicts (mirroring instances_to_coco_json_video)
-> YTVISGroundTruth/YTVISDetections wrap the raw YTVIS JSON and the result
list with the interface YTVOSeval expects -> YTVOSeval computes AP.

CATEGORY_ID MUST MATCH THE DATASET (see postprocess.py's docstring)
-----------------------------------------------------------------------
YTVOSeval matches detections to ground truth PER CATEGORY. This model has no
learned class taxonomy (see query_head.py's/criterion.py's module
docstrings), but postprocess_query_predictions still emits a `category_id`
on every detection, and it MUST equal the real `category_id` used in the
dataset's annotations.json (standard YTVIS/COCO convention: 1-indexed, i.e.
1 for a single-category dataset) or every detection silently fails to match
any ground truth, producing AP=0.0000 regardless of prediction quality. This
was confirmed as the actual root cause of AP staying at exactly 0.0000
throughout an extensive class-collapse investigation (see memory) -- a
synthetic pixel-perfect detection with the old hardcoded category_id=0
scored AP=0.000; the identical detection with category_id=1 scored AP=1.000.
`CONFIG.eval.category_id` (default 1) is threaded through run_inference/
run_evaluation/evaluate; override it if a dataset's annotations.json
actually uses a different category_id.
"""

import datetime
import json
import time

import numpy as np
import torch
from pycocotools import mask as mask_util

from query_tracker.config import CONFIG
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.query_tracker import QueryTracker, build_dataloader_from_root
from query_tracker.videomt_ytvisoeval import YTVOSeval
from query_tracker.ytvis_gt_dt import YTVISDetections, YTVISGroundTruth


def predictions_to_coco_results(video_id: int, postprocessed: dict) -> list[dict]:
    """postprocessed: output of postprocess_query_predictions (one video).
    Mirrors instances_to_coco_json_video's per-instance result-dict format
    (video_id/score/category_id/segmentations), building COCO RLEs from the
    (num_kept, T, H, W) bool mask tensor.

    Warns (does not raise) if a KEPT detection turns out to have ZERO
    foreground pixels in EVERY frame -- this should be structurally
    impossible (mask_confidence_scores, which gates keep_threshold in
    postprocess.py, requires fg_pixel_count > 0 to score above 0.0, and
    keep_threshold > 0.0 in every sane config), so seeing this warning fire
    means either keep_threshold <= 0.0 or mask_confidence_scores/
    postprocess_query_predictions' keep logic has a real bug -- not just
    YTVOSeval's own confusingly-named "Mask sizes...may not match!" message
    (videomt_ytvisoeval.py's computeIoU), which fires on ANY detection/GT
    pair with zero total mask overlap -- including the (very common, and
    completely normal) case of a correctly-empty detection/GT pair being
    compared against every OTHER unrelated GT track in a multi-object video.
    That warning alone does not indicate a bug; THIS one would."""
    scores = postprocessed["scores"].tolist()
    labels = postprocessed["labels"].tolist()
    masks = postprocessed["masks"].cpu().numpy()  # (num_kept, T, H, W) bool

    results = []
    for score, label, instance_masks in zip(scores, labels, masks):
        if not instance_masks.any():
            print(
                f"  WARNING [video {video_id}]: a KEPT detection (score={score:.4f}) has ZERO "
                f"foreground pixels in EVERY frame -- this should be impossible given "
                f"postprocess.py's keep logic; see predictions_to_coco_results' docstring.",
                flush=True,
            )
        segms = [
            mask_util.encode(np.asfortranarray(frame_mask[:, :, None].astype(np.uint8)))[0]
            for frame_mask in instance_masks
        ]
        for rle in segms:
            rle["counts"] = rle["counts"].decode("utf-8")
        results.append({
            "video_id": video_id,
            "score": float(score),
            "category_id": int(label),
            "segmentations": segms,
        })
    return results


@torch.no_grad()
def run_inference(
    model: QueryTracker,
    root_path: str,
    num_frames: int = CONFIG.data.num_frames,
    image_resolution: int = CONFIG.data.image_resolution,
    patch_size: int = CONFIG.model.patch_size,
    device: torch.device = CONFIG.eval.device,
    mask_threshold: float = CONFIG.eval.mask_threshold,
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    num_workers: int = CONFIG.data.num_workers,
    log_every: int = CONFIG.eval.log_every,
) -> list[dict]:
    """Runs the model over every video in root_path's val split and returns
    a flat list of COCO-format detection result dicts, ready for
    YTVISDetections/YTVOSeval.

    Logs periodic progress every `log_every` videos: running average
    dataloading / inference / postprocess time per video, total, and an ETA
    for the remaining videos -- mirroring detectron2's inference_on_dataset
    progress format (the "Inference done N/M ... s/iter ... ETA=..." lines),
    though "postprocess" (query logits -> scored detections -> COCO RLEs)
    stands in for detectron2's separate DatasetEvaluator.process() step,
    since this pipeline has no such separate evaluator-side accumulation
    phase -- see module docstring.
    """
    model.eval()

    dataloader = build_dataloader_from_root(
        root_path,
        num_frames=num_frames,
        batch_size=1,
        is_train=False,
        num_workers=num_workers,
        image_resolution=image_resolution,
        patch_size=patch_size,
    )
    total_videos = len(dataloader.dataset)

    all_results = []
    dataload_time = inference_time = postprocess_time = 0.0
    num_done = 0
    num_zero_detection_videos = 0
    start = time.perf_counter()

    iter_start = time.perf_counter()
    for batch in dataloader:
        dataload_time += time.perf_counter() - iter_start

        for sample in batch:
            t0 = time.perf_counter()
            images = sample["image"].to(device)
            patch_h = sample["height"] // patch_size
            patch_w = sample["width"] // patch_size
            outputs = model(images, patch_h, patch_w)
            t1 = time.perf_counter()

            # (1, T, Q, ...) -> (T, Q, ...): postprocess_query_predictions
            # operates on one video, batch dim is always 1 here (see
            # QueryTracker's forward docstring on why B=1 in practice).
            postprocessed = postprocess_query_predictions(
                outputs["mask_logits"][0], mask_threshold=mask_threshold, keep_threshold=keep_threshold,
                category_id=category_id,
            )
            if postprocessed["scores"].numel() == 0:
                num_zero_detection_videos += 1
                print(
                    f"  [video {sample['video_id']}] 0 queries kept "
                    f"(max mask confidence: {postprocessed['max_mask_confidence']:.4f}, "
                    f"keep_threshold: {keep_threshold})",
                    flush=True,
                )
            all_results.extend(predictions_to_coco_results(sample["video_id"], postprocessed))
            t2 = time.perf_counter()

            inference_time += t1 - t0
            postprocess_time += t2 - t1
            num_done += 1

            if num_done % log_every == 0 or num_done == total_videos:
                elapsed = time.perf_counter() - start
                per_iter = elapsed / num_done
                eta = datetime.timedelta(seconds=int(per_iter * (total_videos - num_done)))
                print(
                    f"Inference done {num_done}/{total_videos}. "
                    f"Dataloading: {dataload_time / num_done:.4f} s/iter. "
                    f"Inference: {inference_time / num_done:.4f} s/iter. "
                    f"Postprocess: {postprocess_time / num_done:.4f} s/iter. "
                    f"Total: {per_iter:.4f} s/iter. ETA={eta}",
                    flush=True,
                )

        iter_start = time.perf_counter()

    if num_zero_detection_videos:
        print(
            f"WARNING: {num_zero_detection_videos}/{total_videos} videos produced 0 detections "
            f"(see per-video 'max mask confidence' lines above). If this is most/all videos, AP "
            f"will come back as nan -- check whether this is expected (e.g. still early in "
            f"training, mask predictions aren't confident enough yet) vs. a real regression.",
            flush=True,
        )

    return all_results


def run_evaluation(
    model: QueryTracker,
    root_path: str,
    num_frames: int = CONFIG.data.num_frames,
    image_resolution: int = CONFIG.data.image_resolution,
    patch_size: int = CONFIG.model.patch_size,
    device: torch.device | str = CONFIG.eval.device,
    mask_threshold: float = CONFIG.eval.mask_threshold,
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    num_workers: int = CONFIG.data.num_workers,
    log_every: int = CONFIG.eval.log_every,
) -> dict[str, float]:
    """Runs inference + AP/IoU scoring against `root_path` using an
    ALREADY-BUILT model's current in-memory weights (no checkpoint reload) --
    this is what train.py's periodic in-training eval calls directly, always
    against the test split, never the train split. `evaluate()` below is a
    thin wrapper for standalone use (a script/CLI run against a saved
    checkpoint) that builds the model first, then delegates here.

    IMPORTANT: `category_id` MUST match the `category_id` actually used in
    `root_path`'s annotations.json (see postprocess_query_predictions'
    docstring) -- a mismatch here silently produces AP=0.0000 regardless of
    prediction quality, since YTVOSeval matches detections to ground truth
    per category. This was a real, previously-undiagnosed bug: postprocess.py
    hardcoded labels=0 while every dataset used here has category_id=1,
    which explained AP staying at exactly 0.0000 throughout an extensive
    class-collapse investigation (see memory) -- independent of every
    training-time fix attempted, since none of them could have mattered.

    Returns:
        dict of {metric_name: value} from YTVOSeval.stats (AP, AP50, AP75,
        APs, APm, APl, AR1, AR10, plus the four extra keys VidEoMT's
        _summarizeDets computes -- see YTVOSeval.summarize's stats layout).
    """
    device_t = torch.device(device)
    results = run_inference(
        model, root_path, num_frames, image_resolution, patch_size, device_t,
        mask_threshold, keep_threshold, category_id, num_workers, log_every,
    )

    with open(f"{root_path}/annotations.json") as f:
        gt_data = json.load(f)
    gt = YTVISGroundTruth(gt_data)

    if len(results) == 0:
        return {name: float("nan") for name in _STAT_NAMES}

    dt = YTVISDetections(results, gt)
    coco_eval = YTVOSeval(gt, dt)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return dict(zip(_STAT_NAMES, coco_eval.stats.tolist()))


def evaluate(
    root_path: str,
    checkpoint_path: str,
    query_tracker_checkpoint: str | None = None,
    num_frames: int = CONFIG.data.num_frames,
    image_resolution: int = CONFIG.data.image_resolution,
    patch_size: int = CONFIG.model.patch_size,
    mask_threshold: float = CONFIG.eval.mask_threshold,
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    device: str = CONFIG.eval.device,
    num_workers: int = CONFIG.data.num_workers,
    log_every: int = CONFIG.eval.log_every,
) -> dict[str, float]:
    """
    Args:
        root_path: dataset root (see query_tracker.py's docstring for layout);
            evaluated on whatever `annotations.json` there contains.
        checkpoint_path: full VGGT-Omega checkpoint, for the frozen aggregator.
        query_tracker_checkpoint: optional path to a QueryTracker training
            checkpoint (as saved by train.py's _save_checkpoint) to load
            query_head weights from. If omitted, evaluates a freshly
            constructed (untrained) query_head -- only useful for a
            pipeline smoke test, not real numbers.

    Returns:
        See run_evaluation.
    """
    device_t = torch.device(device)
    model = QueryTracker(checkpoint_path=checkpoint_path, patch_size=patch_size).to(device_t)
    if query_tracker_checkpoint is not None:
        state = torch.load(query_tracker_checkpoint, map_location=device_t)
        model.load_state_dict(state["model"])

    return run_evaluation(
        model, root_path, num_frames, image_resolution, patch_size, device_t,
        mask_threshold, keep_threshold, category_id, num_workers, log_every,
    )


_STAT_NAMES = [
    "AP", "AP50", "AP75", "APs", "APm", "APl",
    "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
]

