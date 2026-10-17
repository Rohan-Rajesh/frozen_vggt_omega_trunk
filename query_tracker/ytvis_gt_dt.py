"""
Minimal ground-truth/detection containers for YTVOSeval (videomt_ytvisoeval.py),
replacing detectron2's ytvis_api.ytvos.YTVOS/loadRes -- no detectron2
dependency, built directly from a YTVIS-style JSON schema carrying BOX
annotations (see eval.py's module docstring for why this model evaluates
box AP, not mask AP -- see query_head.py's module docstring, "BOX
REGRESSION, NOT MASK PREDICTION") and from postprocess.py's per-video
detection dicts (for predictions).

YTVOSeval (bbox iouType) only ever calls four methods on its cocoGt/cocoDt
objects: getVidIds(), getCatIds(), getAnnIds(vidIds=, catIds=),
loadAnns(ids) -- annToRLE is NOT called in bbox mode (see
videomt_ytvisoeval.py's _prepare, which only converts to RLE for
iouType=='segm'); instead each annotation dict must carry a "bboxes" field
(a list of per-frame [x, y, w, h] or None, same convention "segmentations"
used in the mask-era design) directly. This module implements exactly that
surface, nothing more.
"""


class YTVISGroundTruth:
    """Wraps a YTVIS-schema dict with "bboxes" annotations (see module
    docstring) with the interface YTVOSeval expects. Annotations keep their
    `iscrowd` field if present (defaults to 0 -- this dataset format has no
    crowd annotations), and `areas` is computed per-frame from each frame's
    box if not already provided.
    """

    def __init__(self, data: dict) -> None:
        self.videos = {v["id"]: v for v in data["videos"]}
        self.categories = {c["id"]: c for c in data.get("categories", [])}
        self.anns = {}
        for ann in data["annotations"]:
            ann = dict(ann)
            ann.setdefault("iscrowd", 0)
            if "areas" not in ann:
                ann["areas"] = [_box_area(box) for box in ann["bboxes"]]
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


class YTVISDetections:
    """Wraps a flat list of per-instance detection dicts (one per (video,
    detected instance), matching predictions_to_coco_results' output format:
    {"video_id", "score", "category_id", "bboxes"}) with the interface
    YTVOSeval expects. Assigns each detection a synthetic sequential `id`
    (YTVOSeval needs unique ann ids for matching bookkeeping).
    """

    def __init__(self, results: list[dict], gt: YTVISGroundTruth) -> None:
        self.gt = gt
        self.anns = {}
        for i, result in enumerate(results):
            ann = dict(result)
            ann["id"] = i + 1
            ann.setdefault("iscrowd", 0)
            ann["areas"] = [_box_area(box) for box in ann["bboxes"]]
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


def _box_area(box) -> float:
    """box: [x, y, w, h] or None/[]. Returns 0.0 for an absent box."""
    if not box:
        return 0.0
    return float(box[2] * box[3])

