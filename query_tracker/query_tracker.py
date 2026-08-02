"""
Central model file for the VidEoMT-style query-tracking head built on top of
VGGT-Omega's frozen aggregator.

Dataset layout expected under `root_path`:
    root_path/
        annotations.json
        frames/
            <video_id>/
                frame_xxxx.jpg

`forward(images, patch_h, patch_w)` predicts on a single video's frames:
runs the frozen aggregator via `frames_to_patch_tokens`, then feeds the
resulting patch tokens through `QueryHead` for query propagation/mask
prediction. It does NOT iterate a dataset itself -- that's the training/
inference loop's job (see query_tracker/train.py), so forward can be called
under a standard per-step optimizer loop like any other nn.Module.

`build_dataloader_from_root` is kept as a convenience for callers (training
scripts, notebooks) that want a dataloader for `root_path` without wiring up
ytvis_dataloader.build_dataloader's args by hand.

Pass `query_head_checkpoint_path` to warm-start QueryHead's L2 blocks,
queries, query_updater, mask_head, and upscale stages from a trimmed VidEoMT
checkpoint (see `load_query_head_warmstart`'s docstring for exactly which
keys transfer and which are intentionally skipped -- e.g. class_head, whose
shape differs since VidEoMT's checkpoint has a different class count).
"""

import os
import warnings

import torch
import torch.nn as nn

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens
from query_tracker.config import CONFIG
from query_tracker.query_head import QueryHead
from query_tracker.ytvis_dataloader import build_dataloader

_ANNOTATIONS_FILENAME = "annotations.json"
_FRAMES_DIRNAME = "frames"

_STATE_DICT_WRAPPER_KEYS = ("model", "state_dict", "model_state_dict")


def _unwrap_state_dict(loaded: dict) -> dict:
    """torch.load can return either a bare {param_name: tensor} state_dict,
    or a wrapper dict (e.g. {"model": {...}, "optimizer": {...}, ...}, as
    train.py's own _save_checkpoint produces, or whatever a given checkpoint
    author chose). Unwraps one of the common wrapper key names if the
    top-level dict isn't already a state_dict itself (state_dicts have
    tensor values; wrapper dicts have a mix of dict/other values at the top
    level, so a tensor-valued top level is treated as "already unwrapped")."""
    if all(torch.is_tensor(v) for v in loaded.values()):
        return loaded
    for key in _STATE_DICT_WRAPPER_KEYS:
        if key in loaded and isinstance(loaded[key], dict):
            return loaded[key]
    return loaded


def _load_aggregator_weights(aggregator: Aggregator, checkpoint_path: str) -> None:
    state_dict = _unwrap_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    prefix = "aggregator."
    aggregator_state = {
        key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)
    }
    if not aggregator_state:
        raise ValueError(
            f"No keys with prefix '{prefix}' found in {checkpoint_path}; "
            "is this a full VGGT-Omega checkpoint?"
        )
    aggregator.load_state_dict(aggregator_state, strict=True)


def load_query_head_warmstart(query_head: QueryHead, checkpoint_path: str) -> None:
    """Warm-starts QueryHead from a trimmed VidEoMT checkpoint containing
    only the submodules that structurally match ours: `blocks.*` (the L2
    transformer blocks), `q.weight`, `query_updater.*`, `mask_head.*`,
    `upscale.*`, and `norm.*` (the query-stream LayerNorm applied after each
    L2 block -- see QueryHead.__init__'s docstring on `self.norm` for why
    this is load-bearing, not decorative: it's what keeps output_queries'
    scale bounded across fuse_queries' frame-to-frame recurrence).

    One kind of checkpoint key is expected to NOT apply and is skipped (with
    a warning, not an error -- this is the known, expected shape of this
    partial warm-start, not a sign of a wrong/corrupted file):
      - `class_head.weight`/`.bias`: shape mismatch. VidEoMT's checkpoint has
        41 output classes (its full category set); ours has
        `CONFIG.model.num_classes` (2 = 1 real class + no-object, per this
        project's single-class setup) -- copying a (41, 1024) tensor into a
        (2, 1024) parameter is not meaningful, so class_head keeps its own
        (randomly initialized) weights regardless of what's in the checkpoint.

    `projection.*` has no counterpart in the checkpoint at all (VidEoMT has
    no equivalent of the 2048->1024 adapter this repo needs) and is left
    untouched, same as `class_head`.

    Accepts either a bare state_dict or a wrapper dict with the actual
    state_dict under a "model"/"state_dict"/"model_state_dict" key (common
    checkpoint-export convention -- unwrapped automatically, see
    `_unwrap_state_dict`).
    """
    checkpoint_state = _unwrap_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model_state = query_head.state_dict()

    matched = {}
    skipped_no_param = []
    skipped_shape_mismatch = []
    for key, value in checkpoint_state.items():
        if key not in model_state:
            skipped_no_param.append(key)
            continue
        if value.shape != model_state[key].shape:
            skipped_shape_mismatch.append((key, tuple(value.shape), tuple(model_state[key].shape)))
            continue
        matched[key] = value

    if not matched:
        raise ValueError(
            f"No keys from {checkpoint_path} matched QueryHead's parameters/buffers by name and "
            "shape; is this the right checkpoint?"
        )

    query_head.load_state_dict(matched, strict=False)

    if skipped_no_param:
        warnings.warn(
            f"load_query_head_warmstart: {len(skipped_no_param)} checkpoint keys have no matching "
            f"QueryHead parameter and were skipped: {skipped_no_param}",
            stacklevel=2,
        )
    if skipped_shape_mismatch:
        details = ", ".join(f"{k} (checkpoint {ck} vs model {mk})" for k, ck, mk in skipped_shape_mismatch)
        warnings.warn(
            f"load_query_head_warmstart: {len(skipped_shape_mismatch)} checkpoint keys matched by "
            f"name but not shape and were skipped: {details}",
            stacklevel=2,
        )


class QueryTracker(nn.Module):
    """Frozen VGGT-Omega aggregator -> patch tokens -> QueryHead.

    `forward(images, patch_h, patch_w)` predicts on one video's frames. Does
    not own or iterate a dataset -- see `build_dataloader_from_root` for a
    dataloader over the layout described in the module docstring, and
    query_tracker/train.py for the training loop that drives both together.
    """

    def __init__(
        self,
        checkpoint_path: str,
        patch_size: int = CONFIG.model.patch_size,
        embed_dim: int = CONFIG.model.embed_dim,
        query_dim: int = CONFIG.model.query_dim,
        query_num_heads: int = CONFIG.model.query_num_heads,
        num_queries: int = CONFIG.model.num_queries,
        num_classes: int = CONFIG.model.num_classes,
        l2_depth: int = CONFIG.model.l2_depth,
        query_head_checkpoint_path: str | None = None,
    ) -> None:
        super().__init__()

        self.patch_size = patch_size

        self.aggregator = Aggregator(patch_size=patch_size, embed_dim=embed_dim)
        _load_aggregator_weights(self.aggregator, checkpoint_path)
        self.aggregator.eval()
        for param in self.aggregator.parameters():
            param.requires_grad_(False)

        self.query_head = QueryHead(
            vggt_dim=2 * embed_dim,
            query_dim=query_dim,
            num_queries=num_queries,
            num_classes=num_classes,
            l2_depth=l2_depth,
            num_heads=query_num_heads,
        )
        if query_head_checkpoint_path is not None:
            load_query_head_warmstart(self.query_head, query_head_checkpoint_path)

    def train(self, mode: bool = True) -> "QueryTracker":
        """Keeps the frozen aggregator pinned to eval mode regardless of what
        gets called on this module -- nn.Module.train() recursively sets
        `.training` on every submodule, so a bare `super().train()` would
        silently flip the frozen aggregator back to train mode (e.g. if a
        validation loop calls model.eval() then model.train() to resume)."""
        super().train(mode)
        self.aggregator.eval()
        return self

    def forward(
        self,
        images: torch.Tensor,
        patch_h: int,
        patch_w: int,
        attn_mask_probs: list[float] | None = None,
    ) -> dict:
        """images: (T, 3, H, W) or (B, T, 3, H, W) preprocessed frame batch
        for ONE video (frames_to_patch_tokens unsqueezes a bare (T,3,H,W)).
        attn_mask_probs: optional per-L2-block P_mask for EoMT-style masked
        attention, forwarded to QueryHead.forward unchanged (see
        query_head.py and train.py's mask-annealing schedule). None disables
        masking (plain self-attention, no aux_outputs).

        Returns dict with:
          "patch_tokens": (B, T, N, 2*embed_dim), camera/register tokens stripped.
          "class_logits": (B, T, num_queries, num_classes).
          "mask_logits":  (B, T, num_queries, H_up, W_up).
          "aux_outputs":  list of per-L2-block dicts (see QueryHead.forward),
                          empty unless attn_mask_probs is not None.
        """
        patch_tokens = frames_to_patch_tokens(self.aggregator, images)
        query_out = self.query_head(patch_tokens, patch_h, patch_w, attn_mask_probs=attn_mask_probs)
        return {"patch_tokens": patch_tokens, **query_out}


def build_dataloader_from_root(
    root_path: str,
    num_frames: int = CONFIG.data.num_frames,
    batch_size: int = 1,
    is_train: bool = True,
    num_workers: int = CONFIG.data.num_workers,
    image_resolution: int = CONFIG.data.image_resolution,
    patch_size: int = CONFIG.model.patch_size,
    resize_mode: str = CONFIG.data.resize_mode,
) -> torch.utils.data.DataLoader:
    """Builds a dataloader for the layout in the module docstring:
    root_path/annotations.json + root_path/frames/<video_id>/frame_xxxx.jpg."""
    json_file = os.path.join(root_path, _ANNOTATIONS_FILENAME)
    image_root = os.path.join(root_path, _FRAMES_DIRNAME)
    return build_dataloader(
        json_file,
        image_root,
        num_frames=num_frames,
        batch_size=batch_size,
        is_train=is_train,
        num_workers=num_workers,
        image_resolution=image_resolution,
        patch_size=patch_size,
        resize_mode=resize_mode,
    )

