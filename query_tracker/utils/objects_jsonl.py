"""
Shared objects.jsonl join/classification helpers, used by both
build_annotations.py (per-object annotation gate) and build_dataset.py
(per-video positive/negative sampling gate) so the two scripts' accept/
reject semantics can't silently drift apart.

objects.jsonl is the pipeline's per-object output: one JSON row per object,
keyed by ("batch_id", "video", "obj_id") -- obj_id is the same 0-based
index as {video}_objects.json's "objects" list (verified directly against
real pipeline output: step1_name/category at a given obj_id consistently
names the same object as {video}_objects.json's "objects"[obj_id]).

Each row is classified by its "stage_reached" into one of three outcomes:
  - "judge_accepted"                      -> CATEGORY_RECONSTRUCTABLE (positive)
  - "judge_rejected" or "gated_out_step6"  -> CATEGORY_REJECTED (negative), but
        ONLY if it has a valid mask (segmentation.frames_with_mask > 0 AND
        rle_json is set) AND is not a multi-instance track (stage_reached ==
        "multi_instance" or "multi_instance_track" in gate_failures).
  - anything else (e.g. "mesh_failed", no objects.jsonl row at all) -> None
        (excluded entirely).
"""

import json
from pathlib import Path

# Positive: judge-accepted, reconstructable objects.
CATEGORY_RECONSTRUCTABLE = 1
# Negative: a real, valid-mask object the pipeline explicitly rejected
# (judge_rejected or gated_out_step6) -- supervised with box/mask loss like
# a positive, but excluded from the classifier's positive-class pressure.
CATEGORY_REJECTED = 2

_REJECTED_STAGES = {"judge_rejected", "gated_out_step6"}
_MULTI_INSTANCE_GATE_FAILURE = "multi_instance_track"


def _normalize_batch_id(batch_id: str | None) -> str | None:
    """build_dataset.py/build_annotations.py always derive their own join
    key's batch_id by STRIPPING a batch_XXX directory's "batch_" prefix
    (e.g. "batch_022" -> "022") -- but objects.jsonl's own "batch_id" field
    is not consistently written the same way across pipelines: Nymeria's
    objects.jsonl used the bare form ("000"), while a different (synthetic
    benchmark) pipeline's objects.jsonl was confirmed to already include
    the prefix ("batch_022"). Stripping it here, once, at load time, keeps
    every join key in this bare, directory-derived form regardless of
    which convention a given objects.jsonl happens to use -- without this,
    every single lookup silently misses for a prefixed-batch_id source,
    which was confirmed in practice to make every object in every video
    look "excluded" even though real judge_accepted rows existed."""
    if batch_id is not None and batch_id.startswith("batch_"):
        return batch_id[len("batch_"):]
    return batch_id


def load_objects_jsonl(path: Path) -> dict[tuple[str, str, int], dict]:
    """Return {(batch_id, video, obj_id): row} for every row in the
    objects.jsonl pipeline-output file. batch_id is normalized to the bare
    form (see _normalize_batch_id) regardless of whether this file's own
    "batch_id" field already includes a "batch_" prefix."""
    rows = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (_normalize_batch_id(row.get("batch_id")), row.get("video"), row.get("obj_id"))
            rows[key] = row
    return rows


def has_valid_mask(row: dict, trust_rle: bool = False) -> bool:
    """A real mask exists if segmentation tracking actually produced frames
    with a mask -- rle_json being set is necessary but not sufficient (a
    no_mask object can still have an rle_json path recorded with
    frames_with_mask == 0).

    trust_rle=True drops the frames_with_mask requirement and accepts any
    row with an rle_json path, leaving emptiness to be detected from the
    DECODED masks downstream.

    WHY THAT OPTION EXISTS. frames_with_mask is a cheap PROXY for "this RLE
    actually contains masks", and some real objects.jsonl files do not carry
    it at all. Measured on one such file: 9166 rows, 9166 with rle_json,
    ZERO with frames_with_mask -- so the proxy failed closed and every one
    of the 1786 rejected-stage rows was excluded, costing ~1226 rows that
    DO carry a continuous regression target. The masks themselves were on
    disk the whole time.

    This is safe only because the consumer verifies emptiness directly:
    build_annotations.py computes mask_util.area(rle) per frame and writes
    None where it is zero, so a genuinely empty track still yields
    all-None segmentations rather than a fabricated box. Keep the default
    False -- a row whose metadata says "no mask" should stay excluded when
    that metadata is present and trustworthy.
    """
    if not row.get("rle_json"):
        return False
    if trust_rle:
        return True
    seg = row.get("segmentation") or {}
    return (seg.get("frames_with_mask") or 0) > 0


def is_multi_instance(row: dict) -> bool:
    return (
        row.get("stage_reached") == "multi_instance"
        or _MULTI_INSTANCE_GATE_FAILURE in (row.get("gate_failures") or [])
    )


def object_category(row: dict | None, trust_rle: bool = False) -> int | None:
    """Return the category_id this object should be annotated with, or None
    to exclude it entirely (see module docstring).

    row is None (no objects.jsonl row at all for this (batch_id, video,
    obj_id)) -> excluded, same as any other gate failure.

    trust_rle is passed through to has_valid_mask: see its docstring for
    when an objects.jsonl file omits frames_with_mask entirely and the
    default gate therefore excludes every rejected-stage object.
    """
    if row is None:
        return None

    stage = row.get("stage_reached")
    if stage == "judge_accepted":
        return CATEGORY_RECONSTRUCTABLE

    if stage in _REJECTED_STAGES:
        if not has_valid_mask(row, trust_rle=trust_rle) or is_multi_instance(row):
            return None
        return CATEGORY_REJECTED

    # Anything else (e.g. "mesh_failed", still-in-progress stages) is
    # neither a clean accept nor a judge-based reject -- excluded.
    return None

