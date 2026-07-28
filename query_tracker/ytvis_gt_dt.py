"""
Minimal ground-truth/detection containers for YTVOSeval (videomt_ytvisoeval.py),
replacing detectron2's ytvis_api.ytvos.YTVOS/loadRes -- no detectron2
dependency, built directly from the same YTVIS JSON schema
ytvis_dataloader.py already parses (for ground truth) and from
postprocess.py's per-video detection dicts (for predictions).

YTVOSeval only ever calls four methods on its cocoGt/cocoDt objects:
getVidIds(), getCatIds(), getAnnIds(vidIds=, catIds=), loadAnns(ids), plus
annToRLE(ann, frame_idx) from inside its own _toMask (called as
`coco.annToRLE(...)` on whichever of cocoGt/cocoDt owns that annotation).
This module implements exactly that surface, nothing more.
"""

import itertools

from pycocotools import mask as mask_util


class YTVISGroundTruth:
    """Wraps a YTVIS-schema dict (see ytvis_dataloader.py's docstring) with
    the interface YTVOSeval expects. Annotations keep their `iscrowd` field
    if present (defaults to 0 -- this dataset format has no crowd
    annotations), and `areas` is computed per-frame from each frame's
    segmentation if not already provided.
    """

    def __init__(self, data: dict) -> None:
        self.videos = {v["id"]: v for v in data["videos"]}
        self.categories = {c["id"]: c for c in data.get("categories", [])}
        self.anns = {}
        for ann in data["annotations"]:
            ann = dict(ann)
            ann.setdefault("iscrowd", 0)
            video = self.videos[ann["video_id"]]
            if "areas" not in ann:
                ann["areas"] = [
                    _segmentation_area(seg, video["height"], video["width"]) for seg in ann["segmentations"]
                ]
            self.anns[ann["id"]] = ann

    def getVidIds(self) -> list[int]:
        return list(self.videos.keys())

    def getCatIds(self) -> list[int]:
        return list(self.categories.keys()) or [1]

    def getAnnIds(self, vidIds=None, catIds=None) -> list[int]:
        vid_set = set(vidIds) if vidIds else None
        cat_set = set(catIds) if catIds else None
        return [
            ann_id
            for ann_id, ann in self.anns.items()
            if (vid_set is None or ann["video_id"] in vid_set)
            and (cat_set is None or ann["category_id"] in cat_set)
        ]

    def loadAnns(self, ids) -> list[dict]:
        return [self.anns[i] for i in ids]

    def annToRLE(self, ann: dict, frame_idx: int):
        video = self.videos[ann["video_id"]]
        seg = ann["segmentations"][frame_idx]
        return _to_rle(seg, video["height"], video["width"])


class YTVISDetections:
    """Wraps a flat list of per-instance detection dicts (one per (video,
    detected instance), matching instances_to_coco_json_video's output
    format: {"video_id", "score", "category_id", "segmentations"}) with the
    interface YTVOSeval expects. Assigns each detection a synthetic
    sequential `id` (YTVOSeval needs unique ann ids for matching bookkeeping,
    same as instances_to_coco_json_video's results have none until loaded).
    """

    def __init__(self, results: list[dict], gt: YTVISGroundTruth) -> None:
        self.gt = gt
        self.anns = {}
        for i, result in enumerate(results):
            ann = dict(result)
            ann["id"] = i + 1
            ann.setdefault("iscrowd", 0)
            video = gt.videos[ann["video_id"]]
            ann["areas"] = [_segmentation_area(seg, video["height"], video["width"]) for seg in ann["segmentations"]]
            self.anns[ann["id"]] = ann

    def getAnnIds(self, vidIds=None, catIds=None) -> list[int]:
        vid_set = set(vidIds) if vidIds else None
        cat_set = set(catIds) if catIds else None
        return [
            ann_id
            for ann_id, ann in self.anns.items()
            if (vid_set is None or ann["video_id"] in vid_set)
            and (cat_set is None or ann["category_id"] in cat_set)
        ]

    def loadAnns(self, ids) -> list[dict]:
        return [self.anns[i] for i in ids]

    def annToRLE(self, ann: dict, frame_idx: int):
        video = self.gt.videos[ann["video_id"]]
        seg = ann["segmentations"][frame_idx]
        return _to_rle(seg, video["height"], video["width"])


def _to_rle(seg, height: int, width: int):
    if seg is None or seg == []:
        return None
    if isinstance(seg, dict):
        rle = seg
        if isinstance(rle["counts"], list):
            rle = mask_util.frPyObjects(rle, height, width)
        return rle
    polys = [p for p in seg if len(p) >= 6 and len(p) % 2 == 0]
    if not polys:
        return None
    rles = mask_util.frPyObjects(polys, height, width)
    return mask_util.merge(rles)


def _segmentation_area(seg, height: int, width: int) -> float:
    rle = _to_rle(seg, height, width)
    if rle is None:
        return 0.0
    return float(mask_util.area(rle))
