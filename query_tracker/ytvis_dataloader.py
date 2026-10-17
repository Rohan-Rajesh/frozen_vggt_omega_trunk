"""
Simple self-contained YTVIS dataloader: JSON annotations -> PyTorch tensors.

Loads video frames and per-instance masks from a YTVIS-style annotation JSON,
decodes RLE/polygon segmentations to binary masks, and samples a fixed
number of frames per clip (up- or down-sampling as needed). Also derives a
tight bounding box per instance per frame from each decoded mask (see
_mask_to_bbox) -- the model trains on BOXES, not masks (see query_head.py's
module docstring for why), but the box is DERIVED from the mask annotation
at load time rather than needing a separate box-native annotation source;
both "masks" and "boxes" are returned by __getitem__.

Each instance's "labels" entry is 1 (reconstructable/positive) or 0
(rejected-but-valid-mask/negative), read from its annotation's category_id
(see CATEGORY_RECONSTRUCTABLE below and utils/build_annotations.py's module
docstring, "Object gate") -- NOT forced to 1 unconditionally. A rejected
instance still gets full mask/box decoding and a real GT box (it's a real,
valid-mask object), it's only the classification TARGET that differs; see
criterion.py's loss_labels for how "labels"=0 is actually consumed (its
matched query's class-loss term is excluded entirely, not trained toward
either 0 or 1).

Frames are resized inside __getitem__ (parallelized across DataLoader
workers) using the exact same crop-to-supported-aspect-ratio + resize math as
`vggt_omega.utils.load_fn.load_and_preprocess_images`, so the aggregator's
`forward` never has to preprocess images itself. Masks (and the boxes
derived from them) are cropped/resized identically to their frame so they
stay pixel-aligned.

No detectron2 dependency. Only needs: torch, numpy, pillow, pycocotools.

YTVIS JSON schema expected:
{
  "videos": [
    {"id", "file_names": [...], "height", "width", "length"}
  ],
  "annotations": [
    {"id", "video_id", "category_id", "segmentations": [seg_or_null per frame]}
  ],
  "categories": [...]                       # ignored; "labels" is derived from category_id instead
}
Each `segmentations[frame]` is either a COCO RLE dict, a list of polygons, or
null/empty when the instance is absent in that frame.
"""

import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util

from vggt_omega.utils.load_fn import compute_target_shape
from query_tracker.config import CONFIG

# Sentinel (cx, cy, w, h) marking a frame where a GT instance is NOT present
# -- a box has no natural "all-zero = absent" convention the way a mask does
# ((0,0,0,0) is a degenerate but otherwise valid box, e.g. a real object
# collapsed to a single point), so an explicit out-of-range sentinel is used
# instead. Consumed by consistent_matcher.py's _first_appearance_frames and
# criterion.py's loss_labels' frame-presence check.
ABSENT_BOX_SENTINEL = (-1.0, -1.0, -1.0, -1.0)

# Matches utils/build_annotations.py's CATEGORY_RECONSTRUCTABLE -- a GT
# instance with this category_id is a confirmed-positive (reconstructable)
# object and gets "labels"=1 below; every other category_id (e.g.
# CATEGORY_REJECTED) is a real, valid-mask object the pipeline nonetheless
# rejected, and gets "labels"=0 -- it still gets full box/mask supervision
# (see criterion.py's loss_boxes), just not positive classification
# pressure (see criterion.py's loss_labels).
CATEGORY_RECONSTRUCTABLE = 1


def _largest_component(mask: np.ndarray, min_area_ratio: float = 0.05) -> np.ndarray:
    """mask: (H, W) uint8/bool. Returns a (H, W) bool mask keeping every
    8-connected component whose area is at least `min_area_ratio` of the
    LARGEST component's area, dropping only components smaller than that
    (relative to the mask's own biggest region, not an absolute pixel
    count -- so this scales with the object/frame's own resolution).

    Needed because these annotations' masks occasionally have a genuine,
    small, disconnected stray region far from the main object -- e.g. video
    54's id=83 (a held cup) at frame 92 also has a few dozen stray
    foreground pixels near an unrelated second person's face, presumably
    from the upstream video mask propagation briefly confusing a visually
    similar nearby object for a frame or two (confirmed visually via
    utils/check_annotations.py --force-masks). A per-pixel loss barely
    notices a handful of wrong pixels, but _mask_to_bbox's plain min/max of
    ALL nonzero pixels is not robust to this at all -- one stray pixel far
    away stretches the box to cover both the real object and the noise.

    An earlier version of this function kept ONLY the single largest
    component unconditionally -- wrong, because some instances are
    genuinely multi-region in a given frame (e.g. video 54's id=81, a tray
    track, had components of area 591/17393/148536/19541 at frame 92: two
    substantial, real regions -- likely two physically separate trays --
    plus two small ones, most likely partial-occlusion fragments of the
    same trays rather than noise). Keeping only the largest would have
    silently dropped the second tray's mask/box coverage entirely. The
    ratio threshold (default 5%) keeps both large regions here (19541 /
    148536 ~= 13%) while still dropping the kind of tiny, far-below-5%
    stray blob that motivated this function in the first place (id=83's
    stray region there was on the order of 1% of the main blob's area).
    """
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8,
    )
    if num_labels <= 2:  # 0 or 1 foreground component (plus background) -- nothing to filter
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]  # skip label 0 (background)
    largest_area = areas.max()
    keep_labels = {1 + i for i, area in enumerate(areas) if area >= min_area_ratio * largest_area}
    return np.isin(labels, list(keep_labels))


def _mask_to_bbox(mask: np.ndarray) -> np.ndarray:
    """mask: (H, W) uint8/bool. Returns a (4,) float32 array [cx, cy, w, h]
    normalized to [0,1] by (H, W) -- the tight bounding box of the LARGEST
    connected component of mask's nonzero pixels (see _largest_component),
    or ABSENT_BOX_SENTINEL if mask is entirely zero (see that constant's
    docstring for why an explicit sentinel is needed for boxes, unlike
    masks). Same tight-bbox-from-nonzero-pixels primitive as
    utils/extract_objects.py's _mask_bbox_with_padding, without the padding
    step (padding is a visualization/crop-export concern, not a training-
    target concern)."""
    height, width = mask.shape
    if not mask.any():
        return np.array(ABSENT_BOX_SENTINEL, dtype=np.float32)
    ys, xs = np.nonzero(_largest_component(mask))
    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return np.array([cx, cy, w, h], dtype=np.float32)


def _aspect_ratio_crop_box(width, height, min_aspect_ratio=0.5, max_aspect_ratio=2.0):
    """(left, top, right, bottom) center-crop box matching
    `vggt_omega.utils.load_fn._crop_to_supported_aspect_ratio`, computed from
    (width, height) directly so it can be applied to both a PIL image and a
    same-shape numpy mask array."""
    aspect_ratio = height / max(width, 1)

    if aspect_ratio < min_aspect_ratio:
        crop_width = min(width, max(1, int(round(height / min_aspect_ratio))))
        left = max((width - crop_width) // 2, 0)
        return (left, 0, left + crop_width, height)

    if aspect_ratio > max_aspect_ratio:
        crop_height = min(height, max(1, int(round(width * max_aspect_ratio))))
        top = max((height - crop_height) // 2, 0)
        return (0, top, width, top + crop_height)

    return (0, 0, width, height)


def _resize_masks(frame_masks, crop_box, target_h, target_w):
    """Crop (T, H, W) uint8 masks to `crop_box` and nearest-neighbor resize to
    (target_h, target_w), matching the corresponding frame's preprocessing."""
    left, top, right, bottom = crop_box
    cropped = frame_masks[:, top:bottom, left:right]
    resized = np.stack(
        [
            np.asarray(
                Image.fromarray(frame).resize((target_w, target_h), Image.Resampling.NEAREST)
            )
            for frame in cropped
        ],
        axis=0,
    )
    return resized.astype(np.uint8)


def _decode_segmentation(segm, height, width):
    """Decode one frame's segmentation (RLE dict or polygons) to a (height,
    width) uint8 mask, where (height, width) is the ACTUAL target frame
    size (e.g. the real saved image's dimensions), not necessarily whatever
    the annotation's own encoded size is.

    For an already-RLE dict, `mask_util.decode` decodes at the RLE's own
    embedded `size` field, ignoring the `height`/`width` passed in here --
    if that native size doesn't match the requested (height, width) (seen in
    practice: annotations encoded against a pre-downscale resolution, e.g.
    1408x1408, while the saved frame JPEGs were later downscaled to 512x512
    without updating the annotations), the decoded mask is resized to match.
    Polygon segmentations don't have this problem since `frPyObjects` builds
    the RLE directly at the requested (height, width).
    """
    if segm is None or segm == []:
        return np.zeros((height, width), dtype=np.uint8)

    if isinstance(segm, dict):
        # COCO RLE. `counts` may be an uncompressed list -> compress first.
        rle = segm
        if isinstance(rle["counts"], list):
            rle = mask_util.frPyObjects(rle, height, width)
        mask = mask_util.decode(rle).astype(np.uint8)
        native_h, native_w = mask.shape[:2]
        if (native_h, native_w) != (height, width):
            mask = np.asarray(
                Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
            )
        return mask

    # Polygon list: [[x1, y1, x2, y2, ...], ...]. Keep only valid polygons.
    polys = [p for p in segm if len(p) >= 6 and len(p) % 2 == 0]
    if not polys:
        return np.zeros((height, width), dtype=np.uint8)
    rles = mask_util.frPyObjects(polys, height, width)
    rle = mask_util.merge(rles)
    return mask_util.decode(rle).astype(np.uint8)


def sample_frame_indices(video_length, num_frames, is_train):
    """
    Return exactly `num_frames` frame indices.

    - video_length == num_frames: use all frames.
    - video_length  > num_frames: sample a contiguous window (random start in
      train, centered in eval) so temporal order is preserved.
    - video_length  < num_frames: use every frame, then pad by resampling
      existing indices so the length is exactly `num_frames`.
    """
    if video_length == num_frames:
        idxs = list(range(video_length))

    elif video_length > num_frames:
        if is_train:
            start = random.randint(0, video_length - num_frames)
        else:
            start = (video_length - num_frames) // 2
        idxs = list(range(start, start + num_frames))

    else:  # video_length < num_frames -> upsample
        idxs = list(range(video_length))
        extra = num_frames - video_length
        if is_train:
            pad = [random.randrange(video_length) for _ in range(extra)]
        else:
            # deterministic: evenly spaced repeats
            pad = list(np.linspace(0, video_length - 1, num=extra, dtype=int))
        idxs = sorted(idxs + pad)

    return idxs


class YTVISDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        json_file,
        image_root,
        num_frames=CONFIG.data.num_frames,
        is_train=True,
        image_resolution=CONFIG.data.image_resolution,
        patch_size=CONFIG.model.patch_size,
        resize_mode=CONFIG.data.resize_mode,
    ):
        with open(json_file, "r") as f:
            data = json.load(f)

        # Group annotations by video_id (replaces the YTVOS API index).
        anns_by_vid = defaultdict(list)
        for ann in data["annotations"]:
            anns_by_vid[ann["video_id"]].append(ann)

        self.videos = [(v, anns_by_vid[v["id"]]) for v in data["videos"]]
        self.image_root = image_root
        self.num_frames = num_frames
        self.is_train = is_train
        self.image_resolution = image_resolution
        self.patch_size = patch_size
        self.resize_mode = resize_mode

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, i):
        video, annos = self.videos[i]
        idxs = sample_frame_indices(video["length"], self.num_frames, self.is_train)

        # Use the ACTUAL saved image's dimensions, not video["height"]/["width"]
        # from the JSON -- seen in practice, these can disagree (e.g. annotations
        # encoded against a pre-downscale resolution like 1408x1408, while the
        # saved frame JPEGs were later downscaled to 512x512 without updating
        # the JSON's video-level height/width). Trusting the real image file
        # keeps crop_box/target_h/target_w consistent with what's actually
        # loaded below, and _decode_segmentation independently resizes each
        # mask to match this same real size regardless of what resolution the
        # segmentation itself was encoded at.
        first_frame_path = os.path.join(self.image_root, video["file_names"][idxs[0]])
        with Image.open(first_frame_path) as first_frame:
            W, H = first_frame.size

        # Crop/resize is identical for every frame in a clip (same source H, W),
        # so compute the crop box and target shape once and reuse it.
        crop_box = _aspect_ratio_crop_box(W, H)
        crop_w = crop_box[2] - crop_box[0]
        crop_h = crop_box[3] - crop_box[1]
        target_h, target_w = compute_target_shape(
            crop_w, crop_h, mode=self.resize_mode,
            image_resolution=self.image_resolution, patch_size=self.patch_size,
        )

        # --- Load frames: (T, 3, target_h, target_w) float in [0, 1] ---
        images = []
        for f in idxs:
            path = os.path.join(self.image_root, video["file_names"][f])
            with Image.open(path) as img:
                img = img.convert("RGB")
                img = img.crop(crop_box).resize((target_w, target_h), Image.Resampling.BICUBIC)
                img = np.asarray(img, dtype=np.float32) / 255.0
            images.append(torch.from_numpy(img).permute(2, 0, 1))
        images = torch.stack(images, dim=0)  # (T, 3, target_h, target_w)

        # --- Decode masks at the real (H, W), then crop/resize to match frames ---
        # Masks are still decoded (even though the model trains on BOXES,
        # not masks, see query_head.py's module docstring) because boxes are
        # DERIVED from them below -- annotations.json stores RLE/polygon
        # segmentations, not native boxes, so there's no way to skip this
        # decode step. masks is also kept in the returned dict (not just an
        # intermediate) -- cheap, and useful for check_annotations.py and
        # any future debugging.
        masks_per_instance = []
        boxes_per_instance = []
        labels_per_instance = []
        for ann in annos:
            segs = ann["segmentations"]
            frame_masks = [_decode_segmentation(segs[f], H, W) for f in idxs]
            frame_masks = np.stack(frame_masks, axis=0)  # (T, H, W)
            # Drop instances that never appear in any sampled frame.
            if frame_masks.any():
                frame_masks = _resize_masks(frame_masks, crop_box, target_h, target_w)
                masks_per_instance.append(torch.from_numpy(frame_masks))
                frame_boxes = np.stack([_mask_to_bbox(m) for m in frame_masks], axis=0)  # (T, 4)
                boxes_per_instance.append(torch.from_numpy(frame_boxes))
                # category_id defaults to CATEGORY_RECONSTRUCTABLE (positive)
                # for any annotations.json that predates the 3-way split and
                # never set it at all.
                labels_per_instance.append(
                    1 if ann.get("category_id", CATEGORY_RECONSTRUCTABLE) == CATEGORY_RECONSTRUCTABLE else 0
                )

        if masks_per_instance:
            masks = torch.stack(masks_per_instance, dim=0).to(torch.uint8)  # (N, T, target_h, target_w)
            boxes = torch.stack(boxes_per_instance, dim=0).to(torch.float32)  # (N, T, 4)
            labels = torch.tensor(labels_per_instance, dtype=torch.long)  # (N,)
        else:
            masks = torch.zeros((0, self.num_frames, target_h, target_w), dtype=torch.uint8)
            boxes = torch.zeros((0, self.num_frames, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.long)

        return {
            "video_id": video["id"],
            "frame_idx": idxs,
            "image": images,     # (T, 3, target_h, target_w)
            "masks": masks,      # (N, T, target_h, target_w)
            "boxes": boxes,      # (N, T, 4) -- (cx, cy, w, h) normalized [0,1], ABSENT_BOX_SENTINEL where absent
            "labels": labels,    # (N,) -- 1 = reconstructable (positive), 0 = rejected-but-valid-mask (negative)
            "height": target_h,
            "width": target_w,
        }


def collate_fn(batch):
    """Videos can differ in H/W and instance count, so keep the batch as a list."""
    return batch


def build_dataloader(json_file, image_root, num_frames=CONFIG.data.num_frames, batch_size=1,
                     is_train=True, num_workers=CONFIG.data.num_workers, image_resolution=CONFIG.data.image_resolution,
                     patch_size=CONFIG.model.patch_size, resize_mode=CONFIG.data.resize_mode):
    dataset = YTVISDataset(
        json_file, image_root, num_frames, is_train,
        image_resolution=image_resolution, patch_size=patch_size, resize_mode=resize_mode,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=is_train,
    )


if __name__ == "__main__":
    import sys

    json_file = sys.argv[1]
    image_root = sys.argv[2]
    loader = build_dataloader(json_file, image_root, num_frames=5, is_train=True)

    for batch in loader:
        for sample in batch:
            print(
                f"video {sample['video_id']}: "
                f"images {tuple(sample['image'].shape)}, "
                f"masks {tuple(sample['masks'].shape)}, "
                f"labels {sample['labels'].tolist()}, "
                f"frames {sample['frame_idx']}"
            )
        break

