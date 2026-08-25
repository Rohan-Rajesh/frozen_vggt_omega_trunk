"""
Standalone preprocessing script: converts an LVIS-format annotations JSON
(image-level instance segmentation, reusing COCO's images) into this repo's
YTVIS-style annotations.json + frames/ layout, so LVIS's long-tail object
vocabulary (~1200 categories, including everyday objects YTVIS has none of --
trays, bins, containers, etc.) can be used to pretrain query_head's mask
branch alongside/after YTVIS.

WHY THIS CONVERSION IS VALID FOR THIS REPO'S TRAINING
-----------------------------------------------------------------------
ytvis_dataloader.py already collapses every instance's training label to 1
regardless of category_id (see that module's docstring) and its
sample_frame_indices upsamples a video with fewer real frames than
--num-frames by repeating existing indices (see its "video_length <
num_frames" branch) -- so a single still image is a perfectly valid training
"video": treat each LVIS image as a length-1 YTVIS video, and
sample_frame_indices will replay that one frame --num-frames times to fill
a clip with no dataloader changes required. This teaches the mask branch
spatial mask-proposal quality across LVIS's category diversity; it does NOT
teach temporal tracking (no real motion across repeated identical frames) --
that competence is expected to keep coming from YTVIS, this is purely
about widening WHAT counts as a valid foreground mask target.

SCHEMA MAPPING (see ytvis_dataloader.py's module docstring for the target
schema)
-----------------------------------------------------------------------
  LVIS "images[]" entry          -> one YTVIS "videos[]" entry:
      id                         -> id
      (n/a)                      -> file_names = [<relative path you saved
                                     the downloaded image under>]
      height, width              -> height, width
      (n/a)                      -> length = 1

  LVIS "annotations[]" entry     -> one YTVIS "annotations[]" entry:
      id                         -> id
      image_id                   -> video_id
      category_id                -> category_id (kept for reference; ignored
                                     by training either way)
      segmentation (a single     -> segmentations = [segmentation] (a
      polygon list)                 length-1 list, matching YTVIS's
                                     per-frame-list convention)

Images are NOT downloaded by this script -- LVIS reuses COCO's own images
(via each entry's coco_url, e.g. .../train2017/000000391895.jpg), which you
likely already have locally or would download separately (e.g. via the
lvis-api or a plain wget loop over coco_url). This script only restructures
the JSON and tells you exactly which (image_id -> destination path) mapping
it assumed, via --image-root + coco_url's basename, and WARNS about (does
not crash on) any image file it can't find under --image-root at conversion
time, so you can convert first and backfill missing images after -- pass
--require-images-exist to instead fail loudly on any missing file.

Usage:
    python -m query_tracker.utils.convert_lvis_to_ytvis \
        --lvis-annotations-path /path/to/lvis_v1_train.json \
        --image-root /path/to/train_root/frames \
        --output-path /path/to/train_root/annotations.json \
        [--exclude-category-name person ...] \
        [--require-images-exist]

--image-root should be the SAME frames/ directory you'll point
--train-root-path at (this repo's convention: <root>/frames/ +
<root>/annotations.json) -- images are expected to already be saved there,
named by their coco_url basename (e.g. frames/000000391895.jpg), flat (no
subdirectory), matching file_names entries this script writes.
"""

import argparse
import json
import os
from collections import Counter


def convert_lvis_to_ytvis(
    lvis_data: dict,
    image_root: str,
    exclude_category_ids: set[int],
    require_images_exist: bool,
) -> tuple[dict, list[str]]:
    """Returns (ytvis_style_dict, warnings). Drops any annotation whose
    category_id is in exclude_category_ids; drops any image that ends up
    with zero annotations after that filtering (nothing left to segment)."""
    warnings = []

    anns_by_image_id: dict[int, list[dict]] = {}
    for ann in lvis_data["annotations"]:
        if ann["category_id"] in exclude_category_ids:
            continue
        anns_by_image_id.setdefault(ann["image_id"], []).append(ann)

    videos = []
    annotations = []
    missing_images = 0

    for image in lvis_data["images"]:
        image_annos = anns_by_image_id.get(image["id"], [])
        if not image_annos:
            continue  # nothing left to segment (all excluded, or none to begin with)

        basename = os.path.basename(image["coco_url"])
        full_path = os.path.join(image_root, basename)
        if not os.path.isfile(full_path):
            missing_images += 1
            msg = f"image_id={image['id']}: expected file not found at {full_path}"
            if require_images_exist:
                raise FileNotFoundError(msg)
            warnings.append(msg)

        videos.append({
            "id": image["id"],
            "file_names": [basename],
            "height": image["height"],
            "width": image["width"],
            "length": 1,
        })

        for ann in image_annos:
            annotations.append({
                "id": ann["id"],
                "video_id": image["id"],
                "category_id": ann["category_id"],
                "segmentations": [ann["segmentation"]],
            })

    if missing_images:
        warnings.insert(
            0,
            f"{missing_images} image(s) referenced by kept annotations were not found under "
            f"{image_root} -- see individual warnings below for exact paths. Training will fail "
            f"on these until the images are added (or re-run with --require-images-exist to catch "
            f"this immediately instead of after conversion).",
        )

    categories = [
        c for c in lvis_data.get("categories", []) if c["id"] not in exclude_category_ids
    ]

    return (
        {"videos": videos, "annotations": annotations, "categories": categories},
        warnings,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lvis-annotations-path", required=True, help="Path to an LVIS-format JSON (e.g. lvis_v1_train.json).")
    parser.add_argument(
        "--image-root", required=True,
        help="Directory the converted file_names will be relative to -- images are expected to "
             "already be saved here, flat, named by their coco_url basename (this repo's "
             "convention: point this at <train_root>/frames).",
    )
    parser.add_argument("--output-path", required=True, help="Where to write the converted YTVIS-style JSON.")
    parser.add_argument(
        "--exclude-category-name", action="append", default=[],
        help="Category name(s) to drop entirely (e.g. --exclude-category-name person), matched "
             "against LVIS categories[].synonyms and the synset's primary name. Repeatable.",
    )
    parser.add_argument(
        "--require-images-exist", action="store_true",
        help="Fail immediately if any kept annotation's image isn't found under --image-root, "
             "instead of converting anyway and warning (default: warn and continue, useful when "
             "converting before finishing an image download pass).",
    )
    args = parser.parse_args()

    with open(args.lvis_annotations_path) as f:
        lvis_data = json.load(f)

    exclude_names = set(args.exclude_category_name)
    exclude_category_ids = {
        c["id"] for c in lvis_data.get("categories", [])
        if exclude_names & (set(c.get("synonyms", [])) | {c["synset"].split(".")[0]})
    }
    if exclude_names and not exclude_category_ids:
        print(f"WARNING: none of {sorted(exclude_names)} matched any LVIS category -- check spelling "
              f"against categories[].synonyms in {args.lvis_annotations_path}")

    converted, warnings = convert_lvis_to_ytvis(
        lvis_data, args.image_root, exclude_category_ids, args.require_images_exist,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(converted, f)

    category_counts = Counter(ann["category_id"] for ann in converted["annotations"])
    id_to_name = {c["id"]: c["synonyms"][0] if c.get("synonyms") else c["synset"] for c in converted["categories"]}
    top_categories = category_counts.most_common(15)

    print(f"Converted {len(converted['videos'])} image(s) / {len(converted['annotations'])} annotation(s) "
          f"({len(exclude_category_ids)} categor{'y' if len(exclude_category_ids) == 1 else 'ies'} excluded)")
    print(f"Wrote {args.output_path}")
    print("\nTop 15 categories by instance count in the converted file:")
    for cat_id, count in top_categories:
        print(f"  {id_to_name.get(cat_id, f'id={cat_id}')}: {count}")

    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings[:20]:
            print(f"  WARNING: {w}")
        if len(warnings) > 20:
            print(f"  ... and {len(warnings) - 20} more")


if __name__ == "__main__":
    main()

