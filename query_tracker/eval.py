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

MASK NMS (see postprocess.py's module docstring, "MASK NMS")
-----------------------------------------------------------------------
mask_confidence_scores has no notion of object identity, so many queries
can independently land overlapping fragments of the same GT object and all
clear keep_threshold -- confirmed via debug_eval.py on a real 55k-iteration
checkpoint (183-196/200 queries kept per video, several near-duplicate
fragment detections on the same object). run_inference now applies greedy
mask_nms (CONFIG.eval.nms_iou_threshold, default 0.5) after keep_threshold
filtering to suppress these before they reach YTVOSeval; pass
nms_iou_threshold=None to disable and see the raw keep_threshold-filtered
set (e.g. for debugging).

MIN-AREA FILTER (see postprocess.py's module docstring, "MIN-AREA FILTER")
-----------------------------------------------------------------------
NMS alone did not fix the dominant failure mode: a video with 0 GT tracks
still kept 100+ detections post-NMS (score up to 0.97, all IoU=0.0000) --
unconditional background hallucination, which NMS cannot suppress since
there's nothing for those detections to overlap. A keep_threshold sweep on
the same run showed real and hallucinated detections are score-interleaved
at the top of the range in every video, so no threshold change fixes this
either. The worst hallucinations were almost all tiny, though, so
run_inference also applies min_area_pixels (CONFIG.eval.min_area_pixels,
default 200) before mask_nms, discarding kept detections below that total
foreground-pixel floor.
"""

import datetime
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools import mask as mask_util

from query_tracker.config import CONFIG
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.query_tracker import QueryTracker, build_dataloader_from_root, load_query_tracker_checkpoint
from query_tracker.videomt_ytvisoeval import YTVOSeval
from query_tracker.ytvis_gt_dt import YTVISDetections, YTVISGroundTruth


def predictions_to_coco_results(
    video_id: int,
    postprocessed: dict,
    frame_indices: list[int] | None = None,
    video_length: int | None = None,
    output_size: tuple[int, int] | None = None,
) -> list[dict]:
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
    masks_tensor = postprocessed["masks"]  # (num_kept, T, H, W) bool

    # QueryHead predicts below the input-image resolution. YTVOSeval compares
    # prediction and GT RLEs directly, so prediction RLEs must use the same
    # spatial size as the annotation video.
    if output_size is not None and tuple(masks_tensor.shape[-2:]) != tuple(output_size):
        masks_tensor = F.interpolate(
            masks_tensor.float(), size=output_size, mode="nearest"
        ).bool()
    masks = masks_tensor.cpu().numpy()

    if frame_indices is not None:
        if video_length is None:
            raise ValueError("video_length is required when frame_indices is provided")
        if len(frame_indices) != masks.shape[1]:
            raise ValueError(
                f"Got {len(frame_indices)} frame indices for {masks.shape[1]} predicted frames"
            )

    results = []
    for score, label, instance_masks in zip(scores, labels, masks):
        if not instance_masks.any():
            print(
                f"  WARNING [video {video_id}]: a KEPT detection (score={score:.4f}) has ZERO "
                f"foreground pixels in EVERY frame -- this should be impossible given "
                f"postprocess.py's keep logic; see predictions_to_coco_results' docstring.",
                flush=True,
            )
        if frame_indices is None:
            indexed_masks = enumerate(instance_masks)
            result_length = len(instance_masks)
        else:
            # Short clips may repeat a source frame. Merge duplicate predictions
            # with OR so each real video frame has exactly one segmentation.
            merged_masks: dict[int, np.ndarray] = {}
            for frame_idx, frame_mask in zip(frame_indices, instance_masks):
                if not 0 <= frame_idx < video_length:
                    raise ValueError(
                        f"Frame index {frame_idx} is outside video {video_id}'s length {video_length}"
                    )
                if frame_idx in merged_masks:
                    merged_masks[frame_idx] = np.logical_or(merged_masks[frame_idx], frame_mask)
                else:
                    merged_masks[frame_idx] = frame_mask
            indexed_masks = merged_masks.items()
            result_length = video_length

        # Use None for unsampled and predicted-empty frames. Encoding an empty
        # mask as a truthy RLE dict confuses this vendored evaluator's `if d`
        # presence checks and can trigger its misleading size warning.
        segms = [None] * result_length
        for frame_idx, frame_mask in indexed_masks:
            if not frame_mask.any():
                continue
            rle = mask_util.encode(
                np.asfortranarray(frame_mask[:, :, None].astype(np.uint8))
            )[0]
            rle["counts"] = rle["counts"].decode("utf-8")
            segms[frame_idx] = rle
        results.append({
            "video_id": video_id,
            "score": float(score),
            "category_id": int(label),
            "segmentations": segms,
        })
    return results


def _sampled_ground_truth_annotation(
    sample: dict,
    mask_size: tuple[int, int],
    category_id: int,
    first_annotation_id: int,
) -> tuple[dict, list[dict]]:
    """Build one virtual-video GT entry and its annotations for the exact
    sampled clip seen by the model.

    This makes clip-level validation compare T predicted frames against the
    same T sampled/cropped GT frames, instead of scoring a five-frame
    prediction as though it covered the entire source video.
    """
    masks = sample["masks"]  # (N, T, H_input, W_input), already frame-aligned
    num_instances, num_frames = masks.shape[:2]
    mask_h, mask_w = mask_size
    if num_instances:
        masks = F.interpolate(
            masks.reshape(num_instances * num_frames, 1, *masks.shape[-2:]).float(),
            size=mask_size,
            mode="nearest",
        ).reshape(num_instances, num_frames, mask_h, mask_w).bool().numpy()
    else:
        masks = np.zeros((0, num_frames, mask_h, mask_w), dtype=bool)

    annotations = []
    for instance_idx, instance_masks in enumerate(masks):
        segmentations = []
        for frame_mask in instance_masks:
            if not frame_mask.any():
                segmentations.append(None)
                continue
            rle = mask_util.encode(
                np.asfortranarray(frame_mask[:, :, None].astype(np.uint8))
            )[0]
            rle["counts"] = rle["counts"].decode("utf-8")
            segmentations.append(rle)
        annotations.append({
            "id": first_annotation_id + instance_idx,
            "video_id": sample["video_id"],
            "category_id": category_id,
            "segmentations": segmentations,
            "iscrowd": 0,
        })

    video = {
        "id": sample["video_id"],
        "height": mask_h,
        "width": mask_w,
        "length": num_frames,
    }
    return video, annotations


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
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_area_pixels: int = CONFIG.eval.min_area_pixels,
    num_workers: int = CONFIG.data.num_workers,
    log_every: int = CONFIG.eval.log_every,
    return_sampled_ground_truth: bool = False,
) -> list[dict] | tuple[list[dict], dict]:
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

    with open(f"{root_path}/annotations.json") as f:
        annotation_data = json.load(f)
    videos_by_id = {video["id"]: video for video in annotation_data["videos"]}
    # Prefer the native RLE canvas when available. Some datasets have stale
    # video-level height/width metadata, while compressed RLEs carry the
    # dimensions YTVOSeval will actually decode.
    eval_size_by_video = {
        video_id: (video["height"], video["width"])
        for video_id, video in videos_by_id.items()
    }
    for ann in annotation_data["annotations"]:
        for seg in ann["segmentations"]:
            if isinstance(seg, dict) and "size" in seg:
                eval_size_by_video[ann["video_id"]] = tuple(seg["size"])
                break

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
    sampled_gt_data = {
        "videos": [],
        "annotations": [],
        "categories": [{"id": category_id, "name": "object"}],
    }
    next_sampled_annotation_id = 1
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
                outputs["mask_logits"][0], outputs["class_logits"][0], mask_threshold=mask_threshold,
                keep_threshold=keep_threshold, category_id=category_id, nms_iou_threshold=nms_iou_threshold,
                min_area_pixels=min_area_pixels,
            )
            if postprocessed["scores"].numel() == 0:
                num_zero_detection_videos += 1
                print(
                    f"  [video {sample['video_id']}] 0 queries kept "
                    f"(max classifier score: {postprocessed['max_class_score']:.4f}, "
                    f"keep_threshold: {keep_threshold})",
                    flush=True,
                )
            if return_sampled_ground_truth:
                # Evaluate the exact deterministic T-frame clip produced by
                # the eval dataloader. Predictions and GT share frame order,
                # length, crop, and spatial resolution.
                all_results.extend(
                    predictions_to_coco_results(sample["video_id"], postprocessed)
                )
                mask_size = tuple(outputs["mask_logits"].shape[-2:])
                sampled_video, sampled_annotations = _sampled_ground_truth_annotation(
                    sample,
                    mask_size=mask_size,
                    category_id=category_id,
                    first_annotation_id=next_sampled_annotation_id,
                )
                sampled_gt_data["videos"].append(sampled_video)
                sampled_gt_data["annotations"].extend(sampled_annotations)
                next_sampled_annotation_id += len(sampled_annotations)
            else:
                # Standalone inference retains source-video coordinates by
                # placing predictions at their sampled source frame indices.
                video_meta = videos_by_id[sample["video_id"]]
                video_length = video_meta.get("length", len(video_meta["file_names"]))
                all_results.extend(
                    predictions_to_coco_results(
                        sample["video_id"],
                        postprocessed,
                        frame_indices=sample["frame_idx"],
                        video_length=video_length,
                        output_size=eval_size_by_video[sample["video_id"]],
                    )
                )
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

    if return_sampled_ground_truth:
        return all_results, sampled_gt_data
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
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_area_pixels: int = CONFIG.eval.min_area_pixels,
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
    results, gt_data = run_inference(
        model, root_path, num_frames, image_resolution, patch_size, device_t,
        mask_threshold, keep_threshold, category_id, nms_iou_threshold, min_area_pixels, num_workers, log_every,
        return_sampled_ground_truth=True,
    )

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
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_area_pixels: int = CONFIG.eval.min_area_pixels,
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
        load_query_tracker_checkpoint(model, query_tracker_checkpoint, device=device_t)

    return run_evaluation(
        model, root_path, num_frames, image_resolution, patch_size, device_t,
        mask_threshold, keep_threshold, category_id, nms_iou_threshold, min_area_pixels, num_workers, log_every,
    )


_STAT_NAMES = [
    "AP", "AP50", "AP75", "APs", "APm", "APl",
    "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
]

