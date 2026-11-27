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
resulting patch tokens through `QueryHead` for query propagation/box
prediction (see query_head.py's module docstring, "BOX REGRESSION, NOT
MASK PREDICTION"). It does NOT iterate a dataset itself -- that's the
training/inference loop's job (see query_tracker/train.py), so forward can
be called under a standard per-step optimizer loop like any other
nn.Module.

`build_dataloader_from_root` is kept as a convenience for callers (training
scripts, notebooks) that want a dataloader for `root_path` without wiring up
ytvis_dataloader.build_dataloader's args by hand.

Pass `query_head_checkpoint_path` to warm-start QueryHead's L2 blocks and
norm from a trimmed VidEoMT checkpoint (see `load_query_head_warmstart`'s
docstring for exactly which keys transfer -- box_head has no VidEoMT
counterpart and always trains from random init, as does track_class_head).
"""

import os
import warnings

import torch
import torch.nn as nn

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens
from query_tracker.config import CONFIG
from query_tracker.query_head import QueryHead
from query_tracker.track_class_head import TrackClassHead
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


def _load_prefixed_weights(module: nn.Module, checkpoint_path: str, prefix: str) -> None:
    """Loads `module` from the `prefix.`-prefixed keys of a full VGGT-Omega
    checkpoint (state_dict keys are "aggregator.*", "camera_head.*",
    "dense_head.*", etc. -- see vggt_omega/models/vggt_omega.py's VGGTOmega
    for the submodule names this checkpoint format uses)."""
    state_dict = _unwrap_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    prefixed_state = {
        key[len(prefix):]: value for key, value in state_dict.items() if key.startswith(prefix)
    }
    if not prefixed_state:
        raise ValueError(
            f"No keys with prefix '{prefix}' found in {checkpoint_path}; "
            "is this a full VGGT-Omega checkpoint?"
        )
    module.load_state_dict(prefixed_state, strict=True)


def _load_aggregator_weights(aggregator: Aggregator, checkpoint_path: str) -> None:
    _load_prefixed_weights(aggregator, checkpoint_path, "aggregator.")


def load_query_head_warmstart(query_head: QueryHead, checkpoint_path: str) -> None:
    """Warm-starts QueryHead from a trimmed VidEoMT checkpoint containing
    only the submodules that structurally match ours: `blocks.*` (the L2
    transformer blocks), `q.weight`, `query_updater.*`, and `norm.*` (the
    query-stream LayerNorm applied after each L2 block -- see QueryHead.
    __init__'s docstring on `self.norm` for why this is load-bearing, not
    decorative: it's what keeps output_queries' scale bounded across
    fuse_queries' frame-to-frame recurrence).

    VidEoMT's checkpoint also contains `mask_head.*`/`upscale.*`/
    `class_head.weight`/`.bias`, which are all skipped (mask_head/upscale/
    have no counterpart at all in this box-regression model -- see
    query_head.py's module docstring, "BOX REGRESSION, NOT MASK
    PREDICTION"; class_head no longer exists here at all -- per-frame
    classification was removed, see query_head.py's "OBJECTNESS, NOT
    RECONSTRUCTABILITY") via the same skipped_no_param/skipped_shape_mismatch paths as
    any other unmatched key, with a warning, not an error. `box_head` has no
    VidEoMT counterpart either and always trains from random init.

    `projection.*` has no counterpart in the checkpoint at all (VidEoMT has
    no equivalent of the 2048->1024 adapter this repo needs) and is left
    untouched.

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
            l2_depth=l2_depth,
            num_heads=query_num_heads,
        )
        if query_head_checkpoint_path is not None:
            load_query_head_warmstart(self.query_head, query_head_checkpoint_path)

        # Clip-level reconstructability classifier. NOT called from
        # forward(): it scores whole ASSEMBLED tracks, which only exist
        # after windowed inference has matched detections across windows
        # (see utils/visualize.py's _run_windowed_inference) or, in
        # training, after the matcher has paired queries to GT tracks (see
        # criterion.py's loss_track_class). Owned here so it lives in the
        # model's state_dict/parameters like any other trained module.
        self.track_class_head = TrackClassHead()

        self._frozen_query_head_modules: list[nn.Module] = []

    def train(self, mode: bool = True) -> "QueryTracker":
        """Keeps the frozen aggregator pinned to eval mode regardless of
        what gets called on this module -- nn.Module.train() recursively
        sets `.training` on every submodule, so a bare `super().train()`
        would silently flip it back to train mode (e.g. if a validation
        loop calls model.eval() then model.train() to resume). Also
        re-pins any QueryHead submodules frozen via freeze_box_branch()
        for the same reason."""
        super().train(mode)
        self.aggregator.eval()
        for module in self._frozen_query_head_modules:
            module.eval()
        return self

    def freeze_box_branch(self) -> None:
        """Freeze the entire box branch, leaving only track_class_head
        trainable -- the PHASE 2 setup.

        Freezes q/query_updater (recurrent query fusion), blocks,
        projection, and box_head (requires_grad=False + pinned eval mode).
        q/query_updater are frozen alongside blocks rather than left
        trainable because they feed blocks' input; changing them while
        blocks stays frozen would perturb output_queries in a way blocks
        was never trained to handle.

        Why this makes phase 2 cheap AND correct: with the box branch
        frozen, every input TrackClassHead consumes (per-frame boxes +
        objectness) is deterministic given the clip, so the class head is
        learning against a FIXED feature distribution rather than chasing a
        moving target. That is also what makes it safe to train the two
        heads in separate phases at different frame spans (5-frame
        contiguous clips for boxes, longer strided spans for tracks) --
        see track_class_head.py's subsample_frame_indices.

        Mirrors the frozen-aggregator pattern above. See train() for why the
        pinned-eval set is tracked in self._frozen_query_head_modules."""
        modules = [
            self.query_head.q, self.query_head.query_updater,
            self.query_head.blocks, self.query_head.projection,
            self.query_head.box_head,
        ]
        for module in modules:
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)
        self._frozen_query_head_modules = list(modules)

    def forward(
        self,
        images: torch.Tensor,
        patch_h: int,
        patch_w: int,
        initial_output_queries: torch.Tensor | None = None,
    ) -> dict:
        """images: (T, 3, H, W) or (B, T, 3, H, W) preprocessed frame batch
        for ONE video (frames_to_patch_tokens unsqueezes a bare (T,3,H,W)).
        initial_output_queries: forwarded unchanged to QueryHead.forward --
        see that method's docstring for WINDOWED INFERENCE (chaining several
        forward() calls into effectively one longer clip by passing each
        call's returned "output_queries" as the next call's
        initial_output_queries, instead of one long recurrent unroll past
        training's clip length). None (default) reproduces existing
        behavior exactly -- every training call already omits this.

        Returns dict with:
          "patch_tokens": (B, T, N, 2*embed_dim), camera/register tokens stripped.
          "box_logits":   (B, T, num_queries, 5) -- (cx, cy, w, h, objectness_logit).
          No "class_logits": per-frame classification was removed (see
                          query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY").
                          Per-frame occupancy is box_logits[..., 4]; clip-level
                          reconstructability is self.track_class_head, scored on
                          ASSEMBLED tracks outside forward().
          "output_queries": (B, num_queries, query_dim) -- this clip's FINAL
                          frame's output_queries; pass as the next windowed
                          call's initial_output_queries (see above).
        """
        patch_tokens = frames_to_patch_tokens(self.aggregator, images)
        query_out = self.query_head(
            patch_tokens, patch_h, patch_w, initial_output_queries=initial_output_queries,
        )
        return {"patch_tokens": patch_tokens, **query_out}


_FROZEN_SUBMODULE_PREFIXES = ("aggregator.",)


def load_query_tracker_checkpoint(
    model: "QueryTracker", checkpoint_path: str, device: torch.device | str = "cpu",
) -> dict:
    """Loads a train.py-saved QueryTracker checkpoint's model weights onto
    an already-constructed `model` (its frozen aggregator must already be
    loaded from a VGGT-Omega checkpoint via QueryTracker's own __init__ --
    this only supplies the TRAINABLE query_head weights).

    `strict=False`: train.py's _save_checkpoint (see that module) excludes
    aggregator.* from what it saves entirely -- it's frozen and always
    reloadable from the original VGGT-Omega checkpoint, so saving it into
    every training checkpoint was pure waste (the aggregator alone is a
    ~1B-parameter model). A plain `strict` load_state_dict against such a
    checkpoint would fail on those NOW-EXPECTED missing keys, mistaking
    "deliberately not saved" for "corrupted checkpoint" -- this function is
    the single place every caller (debug_eval.py, eval.py, visualize.py;
    train.py has its own equivalent via _load_compatible_model_state) should
    use to load a query_tracker_step*.pt checkpoint, rather than calling
    model.load_state_dict directly and re-deriving this allow-list.

    NOTE: a checkpoint saved by the pre-box-regression (mask-based)
    architecture is NOT loadable here or anywhere else in this codebase --
    mask_head/upscale/depth_fusion have no box-regression counterpart at
    all (missing/unexpected keys for those prefixes will correctly raise
    below), and this is not treated as a warm-startable transition (see
    query_head.py's module docstring) -- a genuinely old checkpoint needs a
    fresh training run under the current architecture, not a compatibility
    shim.

    Returns the raw loaded checkpoint dict (e.g. for reading "step").
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # TrackClassHead's input width depends on which CACHE it was trained on:
    # a geometry-only cache gives TRACK_FEATURE_DIM features per frame, an
    # appearance-augmented one gives TRACK_FEATURE_DIM + APPEARANCE_DIM (see
    # track_class_head.py's "APPEARANCE"). QueryTracker.__init__ cannot know
    # which, so it builds the default width and this rebuilds the head to
    # match the checkpoint. Without it, loading an appearance-trained
    # checkpoint dies inside load_state_dict with a bare "size mismatch for
    # track_class_head.input_proj.weight", which says nothing about the
    # actual cause.
    head_weight = checkpoint.get("model", {}).get("track_class_head.input_proj.weight")
    if head_weight is not None:
        ckpt_feature_dim = int(head_weight.shape[1])
        if ckpt_feature_dim != model.track_class_head.input_proj.in_features:
            model.track_class_head = TrackClassHead(feature_dim=ckpt_feature_dim).to(device)
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    unexpected = [
        key for key in incompatible.unexpected_keys if not key.startswith(_FROZEN_SUBMODULE_PREFIXES)
    ]
    missing = [
        key for key in incompatible.missing_keys if not key.startswith(_FROZEN_SUBMODULE_PREFIXES)
    ]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} is incompatible with the current model. "
            f"Missing keys: {missing}; unexpected keys: {unexpected}"
        )
    return checkpoint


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

