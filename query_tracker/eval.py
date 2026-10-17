"""
AP/IoU evaluation for QueryTracker, using YTVOSeval (videomt_ytvisoeval.py --
VidEoMT's own AP computation engine, no detectron2 dependency), in BOX
(iouType="bbox") mode -- see query_head.py's module docstring, "BOX
REGRESSION, NOT MASK PREDICTION", for why this model predicts and is
evaluated on boxes, not masks.

Pipeline: QueryTracker predicts per video -> postprocess_query_predictions
resolves query logits to scored per-instance box detections -> detections
are encoded as COCO-format result dicts (bboxes, not segmentations) ->
YTVISGroundTruth/YTVISDetections (ytvis_gt_dt.py) wrap the raw YTVIS-style
JSON and the result list with the interface YTVOSeval expects -> YTVOSeval
(iouType="bbox") computes box AP.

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

BOX NMS (see postprocess.py's module docstring, "BOX NMS")
-----------------------------------------------------------------------
Even with a classifier, nothing guarantees distinct queries won't
independently claim the same real object (or overlapping copies of the same
hallucination) -- run_inference applies greedy box_nms
(CONFIG.eval.nms_iou_threshold, default 0.5) after keep_threshold filtering
to suppress these before they reach YTVOSeval; pass nms_iou_threshold=None
to disable and see the raw keep_threshold-filtered set (e.g. for
debugging).

MIN-AREA FILTER (see postprocess.py's module docstring, "MIN-AREA FILTER")
-----------------------------------------------------------------------
run_inference also applies min_box_area (CONFIG.eval.min_box_area, in
normalized [0,1] coordinate units) before box_nms, discarding kept
detections whose average box area falls below that floor -- a cheap safety
net against degenerate/near-zero-area detections independent of what scores
them.
"""

import datetime
import json
import time

import torch

from query_tracker.config import CONFIG
from query_tracker.postprocess import postprocess_query_predictions
from query_tracker.query_tracker import QueryTracker, build_dataloader_from_root, load_query_tracker_checkpoint
from query_tracker.videomt_ytvisoeval import YTVOSeval
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL
from query_tracker.ytvis_gt_dt import YTVISDetections, YTVISGroundTruth


def predictions_to_coco_results(
    video_id: int,
    postprocessed: dict,
    frame_indices: list[int] | None = None,
    video_length: int | None = None,
    image_size_hw: tuple[int, int] | None = None,
) -> list[dict]:
    """postprocessed: output of postprocess_query_predictions (one video).
    Builds COCO-style result dicts (video_id/score/category_id/bboxes) from
    the (num_kept, T, 4) box tensor -- bboxes are in COCO [x, y, w, h]
    convention, converted here from postprocess_query_predictions' [0,1]-
    normalized (x1, y1, x2, y2), and scaled to the annotation video's real
    pixel dimensions (image_size_hw) so predicted and GT boxes are
    comparable in the same coordinate space.

    Warns (does not raise) if a KEPT detection turns out to have ZERO area
    in EVERY frame -- this should be structurally impossible (a query only
    clears keep_threshold via classifier_scores, which has no direct area
    requirement, but a genuinely degenerate all-zero box every frame would
    indicate a real bug upstream), so seeing this warning fire is worth
    investigating rather than assuming it's benign the way the mask-era
    design's analogous "Mask sizes...may not match!" message could be."""
    scores = postprocessed["scores"].tolist()
    labels = postprocessed["labels"].tolist()
    boxes_tensor = postprocessed["boxes"]  # (num_kept, T, 4) float, [0,1]-normalized x1y1x2y2

    if image_size_hw is not None:
        img_h, img_w = image_size_hw
    else:
        img_h = img_w = 1.0  # stay in normalized coordinates if no real size is known

    boxes = boxes_tensor.cpu().numpy()

    if frame_indices is not None:
        if video_length is None:
            raise ValueError("video_length is required when frame_indices is provided")
        if len(frame_indices) != boxes.shape[1]:
            raise ValueError(
                f"Got {len(frame_indices)} frame indices for {boxes.shape[1]} predicted frames"
            )

    results = []
    for score, label, instance_boxes in zip(scores, labels, boxes):
        x1, y1, x2, y2 = instance_boxes[:, 0], instance_boxes[:, 1], instance_boxes[:, 2], instance_boxes[:, 3]
        widths = (x2 - x1) * img_w
        heights = (y2 - y1) * img_h
        if not (widths > 0).any() and not (heights > 0).any():
            print(
                f"  WARNING [video {video_id}]: a KEPT detection (score={score:.4f}) has ZERO "
                f"area in EVERY frame -- see predictions_to_coco_results' docstring.",
                flush=True,
            )
        pixel_boxes = [
            [float(x1[t] * img_w), float(y1[t] * img_h), float(widths[t]), float(heights[t])]
            for t in range(instance_boxes.shape[0])
        ]

        if frame_indices is None:
            indexed_boxes = list(enumerate(pixel_boxes))
            result_length = len(pixel_boxes)
        else:
            # Short clips may repeat a source frame. Later duplicates simply
            # overwrite earlier ones (unlike the mask-era OR-merge -- there's
            # no natural "union" of two boxes that stays a valid box the way
            # mask union does, so this just keeps the LAST prediction for a
            # repeated frame index).
            merged_boxes: dict[int, list[float]] = {}
            for frame_idx, box in zip(frame_indices, pixel_boxes):
                if not 0 <= frame_idx < video_length:
                    raise ValueError(
                        f"Frame index {frame_idx} is outside video {video_id}'s length {video_length}"
                    )
                merged_boxes[frame_idx] = box
            indexed_boxes = list(merged_boxes.items())
            result_length = video_length

        # None for unsampled/predicted-zero-area frames (same "falsy means
        # absent" convention videomt_ytvisoeval.py's iou_seq expects for
        # segmentations, ported here for bboxes).
        bboxes_out = [None] * result_length
        for frame_idx, box in indexed_boxes:
            if box[2] <= 0 or box[3] <= 0:
                continue
            bboxes_out[frame_idx] = box
        results.append({
            "video_id": video_id,
            "score": float(score),
            "category_id": int(label),
            "bboxes": bboxes_out,
        })
    return results


def _sampled_ground_truth_annotation(
    sample: dict,
    category_id: int,
    first_annotation_id: int,
) -> tuple[dict, list[dict]]:
    """Build one virtual-video GT entry and its annotations for the exact
    sampled clip seen by the model.

    This makes clip-level validation compare T predicted frames against the
    same T sampled/cropped GT frames, instead of scoring a five-frame
    prediction as though it covered the entire source video.

    Uses sample["boxes"] directly -- no resizing needed (unlike the mask-era
    version, which had to resize masks to mask_logits' grid resolution):
    boxes are already normalized to [0,1] by ytvis_dataloader.py, so they're
    resolution-independent and directly comparable against
    predictions_to_coco_results' output once both are scaled to the same
    real pixel dimensions by the caller (image_size_hw)."""
    boxes = sample["boxes"]  # (N, T, 4) float, [0,1]-normalized (cx, cy, w, h), ABSENT_BOX_SENTINEL where absent
    num_instances, num_frames = boxes.shape[:2]
    img_h, img_w = sample["height"], sample["width"]

    sentinel = torch.as_tensor(ABSENT_BOX_SENTINEL, dtype=boxes.dtype)
    present = (boxes != sentinel).any(dim=-1)  # (N, T)

    annotations = []
    for instance_idx in range(num_instances):
        bboxes_out = []
        for t in range(num_frames):
            if not present[instance_idx, t]:
                bboxes_out.append(None)
                continue
            cx, cy, w, h = boxes[instance_idx, t].tolist()
            x = (cx - w / 2) * img_w
            y = (cy - h / 2) * img_h
            bboxes_out.append([x, y, w * img_w, h * img_h])
        annotations.append({
            "id": first_annotation_id + instance_idx,
            "video_id": sample["video_id"],
            "category_id": category_id,
            "bboxes": bboxes_out,
            "iscrowd": 0,
        })

    video = {
        "id": sample["video_id"],
        "height": img_h,
        "width": img_w,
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
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_box_area: float = CONFIG.eval.min_box_area,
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
    though "postprocess" (query logits -> scored detections -> COCO result
    dicts) stands in for detectron2's separate DatasetEvaluator.process()
    step, since this pipeline has no such separate evaluator-side
    accumulation phase -- see module docstring.
    """
    model.eval()

    with open(f"{root_path}/annotations.json") as f:
        annotation_data = json.load(f)
    videos_by_id = {video["id"]: video for video in annotation_data["videos"]}
    eval_size_by_video = {
        video_id: (video["height"], video["width"])
        for video_id, video in videos_by_id.items()
    }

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
                outputs["box_logits"][0], outputs["class_logits"][0],
                keep_threshold=keep_threshold, category_id=category_id, nms_iou_threshold=nms_iou_threshold,
                min_box_area=min_box_area,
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
                # length, crop, and spatial resolution -- both are scaled
                # to the SAMPLED clip's own (sample["height"], sample["width"])
                # pixel dimensions (NOT the source video's real dimensions),
                # matching _sampled_ground_truth_annotation's convention, so
                # predicted and GT boxes are comparable in the same
                # coordinate space.
                all_results.extend(
                    predictions_to_coco_results(
                        sample["video_id"], postprocessed,
                        image_size_hw=(sample["height"], sample["width"]),
                    )
                )
                sampled_video, sampled_annotations = _sampled_ground_truth_annotation(
                    sample,
                    category_id=category_id,
                    first_annotation_id=next_sampled_annotation_id,
                )
                sampled_gt_data["videos"].append(sampled_video)
                sampled_gt_data["annotations"].extend(sampled_annotations)
                next_sampled_annotation_id += len(sampled_annotations)
            else:
                # Standalone inference retains source-video coordinates by
                # placing predictions at their sampled source frame indices,
                # scaled to the SOURCE video's real pixel dimensions (not the
                # sampled/cropped clip's).
                video_meta = videos_by_id[sample["video_id"]]
                video_length = video_meta.get("length", len(video_meta["file_names"]))
                all_results.extend(
                    predictions_to_coco_results(
                        sample["video_id"],
                        postprocessed,
                        frame_indices=sample["frame_idx"],
                        video_length=video_length,
                        image_size_hw=eval_size_by_video[sample["video_id"]],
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
            f"(see per-video 'max classifier score' lines above). If this is most/all videos, AP "
            f"will come back as nan -- check whether this is expected (e.g. still early in "
            f"training, the classifier isn't confident enough yet) vs. a real regression.",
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
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_box_area: float = CONFIG.eval.min_box_area,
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
    per category.

    Returns:
        dict of {metric_name: value} from YTVOSeval.stats (AP, AP50, AP75,
        APs, APm, APl, AR1, AR10, plus the four extra keys VidEoMT's
        _summarizeDets computes -- see YTVOSeval.summarize's stats layout).
    """
    device_t = torch.device(device)
    results, gt_data = run_inference(
        model, root_path, num_frames, image_resolution, patch_size, device_t,
        keep_threshold, category_id, nms_iou_threshold, min_box_area, num_workers, log_every,
        return_sampled_ground_truth=True,
    )

    gt = YTVISGroundTruth(gt_data)

    if len(results) == 0:
        return {name: float("nan") for name in _STAT_NAMES}

    dt = YTVISDetections(results, gt)
    coco_eval = YTVOSeval(gt, dt, iouType="bbox")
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
    keep_threshold: float = CONFIG.eval.keep_threshold,
    category_id: int = CONFIG.eval.category_id,
    nms_iou_threshold: float | None = CONFIG.eval.nms_iou_threshold,
    min_box_area: float = CONFIG.eval.min_box_area,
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
        keep_threshold, category_id, nms_iou_threshold, min_box_area, num_workers, log_every,
    )


_STAT_NAMES = [
    "AP", "AP50", "AP75", "APs", "APm", "APl",
    "AR1", "AR10", "AR100", "ARs", "ARm", "ARl",
]

