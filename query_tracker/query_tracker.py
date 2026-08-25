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
keys transfer).

OPTIONAL DEPTH/POSE (for the temporal-consistency loss -- see criterion.py's
loss_temporal_consistency)
-----------------------------------------------------------------------
VGGT-Omega's released checkpoint also contains a CameraHead and DenseHead
(depth) -- see vggt_omega/models/vggt_omega.py's VGGTOmega, which wraps
Aggregator + these two heads for the model's original camera/depth-
prediction task. This repo's QueryTracker previously only ever built a bare
Aggregator (frames_to_patch_tokens strips camera/register tokens and
returns patch tokens only) -- the heads' weights were present in the
checkpoint but never loaded or invoked.

They're now OPTIONALLY constructed (compute_geometry=True) to supply
per-frame depth + camera extrinsics/intrinsics for
VideoSetCriterion.loss_temporal_consistency, which needs real 3D geometry
to warp a query's predicted mask from frame t-1 into frame t's pixel grid
before comparing (see criterion.py's module docstring for why this loss
exists -- flicker/jitter in the current model's mask predictions).

Reuses the SAME aggregator forward pass already happening for patch tokens
-- CameraHead/DenseHead consume Aggregator's cached intermediate layers
(aggregated_tokens_list, populated at cached_layer_indices=(4,11,17,23) by
construction, see aggregator.py), not a second aggregator call. See
frames_to_patch_tokens' return_aggregator_outputs param, added specifically
for this. Enabling compute_geometry adds negligible overhead (the heads are
architecturally shallow -- CameraHead: 4 attention blocks over only
camera/register tokens; DenseHead: a conv-based DPT decoder, no attention --
and neither duplicates the aggregator's own ~48 full-width transformer
layers).

compute_geometry=False (default) reproduces prior behavior exactly:
camera_head/dense_head are never constructed, frames_to_patch_tokens is
called the old way (no aggregated_tokens_list plumbing), zero overhead.
"""

import os
import warnings

import torch
import torch.nn as nn

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.heads import CameraHead, DenseHead
from vggt_omega.utils.patch_tokens import frames_to_patch_tokens
from vggt_omega.utils.pose_enc import encoding_to_camera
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
    transformer blocks), `q.weight`, `query_updater.*`, `mask_head.*`,
    `upscale.*`, and `norm.*` (the query-stream LayerNorm applied after each
    L2 block -- see QueryHead.__init__'s docstring on `self.norm` for why
    this is load-bearing, not decorative: it's what keeps output_queries'
    scale bounded across fuse_queries' frame-to-frame recurrence).

    VidEoMT's checkpoint also contains `class_head.weight`/`.bias`, which is
    skipped (shape-mismatched -- this model's class_head is a 3-layer MLP
    over [query_embedding; mask stats], a different architecture than
    VidEoMT's own single Linear classifier, see query_head.py's module
    docstring "CLASS_HEAD, TAKE TWO") via the same skipped_shape_mismatch
    path as any other shape mismatch, with a warning, not an error.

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
        compute_geometry: bool = False,
        use_dense_head_for_masks: bool = False,
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.compute_geometry = compute_geometry
        self.use_dense_head_for_masks = use_dense_head_for_masks

        self.aggregator = Aggregator(patch_size=patch_size, embed_dim=embed_dim)
        _load_aggregator_weights(self.aggregator, checkpoint_path)
        self.aggregator.eval()
        for param in self.aggregator.parameters():
            param.requires_grad_(False)

        # See module docstring, "OPTIONAL DEPTH/POSE". Frozen, same
        # checkpoint, only constructed when a caller actually needs
        # depth/extrinsics/intrinsics -- either train.py's temporal-
        # consistency loss (compute_geometry) or the mask branch's depth
        # fusion (use_dense_head_for_masks, see query_head.py's
        # DEPTH-FUSED MASK PREDICTION) -- eval/inference paths that need
        # neither never build these and pay zero overhead. dense_head is
        # shared by both flags (constructed once if EITHER is set) since
        # it's the same frozen module either way; camera_head is only ever
        # needed for compute_geometry's extrinsics/intrinsics.
        self.camera_head: CameraHead | None = None
        self.dense_head: DenseHead | None = None
        if compute_geometry:
            self.camera_head = CameraHead(dim_in=2 * embed_dim)
            _load_prefixed_weights(self.camera_head, checkpoint_path, "camera_head.")
            self.camera_head.eval()
            for param in self.camera_head.parameters():
                param.requires_grad_(False)

        if compute_geometry or use_dense_head_for_masks:
            self.dense_head = DenseHead(dim_in=2 * embed_dim, patch_size=patch_size)
            _load_prefixed_weights(self.dense_head, checkpoint_path, "dense_head.")
            self.dense_head.eval()
            for param in self.dense_head.parameters():
                param.requires_grad_(False)

        self.query_head = QueryHead(
            vggt_dim=2 * embed_dim,
            query_dim=query_dim,
            num_queries=num_queries,
            l2_depth=l2_depth,
            num_heads=query_num_heads,
            use_dense_head_for_masks=use_dense_head_for_masks,
        )
        if query_head_checkpoint_path is not None:
            load_query_head_warmstart(self.query_head, query_head_checkpoint_path)

        self._frozen_query_head_modules: list[nn.Module] = []

    def train(self, mode: bool = True) -> "QueryTracker":
        """Keeps the frozen aggregator (and camera_head/dense_head, if built)
        pinned to eval mode regardless of what gets called on this module --
        nn.Module.train() recursively sets `.training` on every submodule, so
        a bare `super().train()` would silently flip them back to train mode
        (e.g. if a validation loop calls model.eval() then model.train() to
        resume). Also re-pins any QueryHead submodules frozen via
        freeze_mask_branch() for the same reason."""
        super().train(mode)
        self.aggregator.eval()
        if self.camera_head is not None:
            self.camera_head.eval()
        if self.dense_head is not None:
            self.dense_head.eval()
        for module in self._frozen_query_head_modules:
            module.eval()
        return self

    def freeze_mask_branch(self) -> None:
        """Freezes everything upstream of class_head (requires_grad=False +
        pinned eval mode) for a class-head-only fine-tune stage: q/
        query_updater (recurrent query fusion, feeds into blocks), blocks,
        mask_head, upscale, and depth_fusion (if built -- see
        use_dense_head_for_masks). Only query_head.class_head is left
        trainable. q/query_updater are frozen alongside blocks -- not left
        trainable -- because they feed blocks' input; changing them while
        blocks stays frozen would perturb output_queries in a way blocks was
        never trained to handle, working against a clean class-head-only
        fine-tune. depth_fusion is included because it sits directly in the
        mask-logit computation path (modifies upscaled_features before
        mask_head's dot product, see query_head.py's _fuse_depth) -- leaving
        it trainable while upscale/mask_head are frozen would defeat the
        point of freezing the mask branch. Mirrors the frozen-aggregator
        pattern above. See train() for why the pinned-eval set is tracked
        in self._frozen_query_head_modules rather than hardcoded there."""
        modules = [
            self.query_head.q, self.query_head.query_updater,
            self.query_head.blocks, self.query_head.mask_head, self.query_head.upscale,
        ]
        if self.query_head.depth_fusion is not None:
            modules.append(self.query_head.depth_fusion)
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
        attn_mask_probs: list[float] | None = None,
        initial_output_queries: torch.Tensor | None = None,
    ) -> dict:
        """images: (T, 3, H, W) or (B, T, 3, H, W) preprocessed frame batch
        for ONE video (frames_to_patch_tokens unsqueezes a bare (T,3,H,W)).
        attn_mask_probs: optional per-L2-block P_mask for EoMT-style masked
        attention, forwarded to QueryHead.forward unchanged (see
        query_head.py and train.py's mask-annealing schedule). None disables
        masking (plain self-attention, no aux_outputs).
        initial_output_queries: forwarded unchanged to QueryHead.forward --
        see that method's docstring for WINDOWED INFERENCE (chaining several
        forward() calls into effectively one longer clip by passing each
        call's returned "output_queries" as the next call's
        initial_output_queries, instead of one long recurrent unroll past
        training's clip length). None (default) reproduces existing
        behavior exactly -- every training call already omits this.

        Returns dict with:
          "patch_tokens": (B, T, N, 2*embed_dim), camera/register tokens stripped.
          "mask_logits":  (B, T, num_queries, H_up, W_up).
          "class_logits": (B, T, num_queries) -- see QueryHead.predict_class_logits
                          and postprocess.py's classifier_scores.
          "output_queries": (B, num_queries, query_dim) -- this clip's FINAL
                          frame's output_queries; pass as the next windowed
                          call's initial_output_queries (see above).
          "aux_outputs":  list of per-L2-block dicts (see QueryHead.forward),
                          empty unless attn_mask_probs is not None.
          "depth", "extrinsics", "intrinsics": only present if this
                          QueryTracker was constructed with
                          compute_geometry=True (see module docstring,
                          "OPTIONAL DEPTH/POSE") -- (B, T, H_d, W_d, 1),
                          (B, T, 3, 4), (B, T, 3, 3) respectively, for
                          VideoSetCriterion.loss_temporal_consistency.
                          "depth"/"depth_confidence" are ALSO computed (and
                          included in the returned dict) whenever this
                          QueryTracker was constructed with
                          use_dense_head_for_masks=True, in which case they
                          are additionally fed into QueryHead as an input
                          to mask prediction -- see query_head.py's
                          DEPTH-FUSED MASK PREDICTION. The two flags share
                          one underlying dense_head call when both are set
                          (no redundant forward pass).
        """
        need_aggregator_internals = self.compute_geometry or self.use_dense_head_for_masks
        if need_aggregator_internals:
            patch_tokens, aggregated_tokens_list, patch_token_start = frames_to_patch_tokens(
                self.aggregator, images, return_aggregator_outputs=True,
            )
        else:
            patch_tokens = frames_to_patch_tokens(self.aggregator, images)

        depth = depth_confidence = None
        extrinsics = intrinsics = None
        if need_aggregator_internals:
            batched_images = images if images.dim() == 5 else images.unsqueeze(0)
            with torch.no_grad():
                with torch.autocast(device_type="cuda", enabled=False):
                    depth, depth_confidence = self.dense_head(
                        aggregated_tokens_list, images=batched_images, patch_token_start=patch_token_start,
                    )
                    if self.compute_geometry:
                        image_size_hw = (batched_images.shape[-2], batched_images.shape[-1])
                        pose_enc = self.camera_head(aggregated_tokens_list, patch_token_start=patch_token_start)
                        extrinsics, intrinsics = encoding_to_camera(pose_enc.float(), image_size_hw)

        query_out = self.query_head(
            patch_tokens, patch_h, patch_w, attn_mask_probs=attn_mask_probs,
            initial_output_queries=initial_output_queries,
            depth=depth if self.use_dense_head_for_masks else None,
            depth_confidence=depth_confidence if self.use_dense_head_for_masks else None,
        )
        outputs = {"patch_tokens": patch_tokens, **query_out}

        if need_aggregator_internals:
            outputs["depth"] = depth
            outputs["depth_confidence"] = depth_confidence
        if self.compute_geometry:
            outputs["extrinsics"] = extrinsics
            outputs["intrinsics"] = intrinsics

        return outputs


_FROZEN_SUBMODULE_PREFIXES = ("aggregator.", "camera_head.", "dense_head.")


def load_query_tracker_checkpoint(
    model: "QueryTracker", checkpoint_path: str, device: torch.device | str = "cpu",
) -> dict:
    """Loads a train.py-saved QueryTracker checkpoint's model weights onto
    an already-constructed `model` (its frozen aggregator/camera_head/
    dense_head must already be loaded from a VGGT-Omega checkpoint via
    QueryTracker's own __init__ -- this only supplies the TRAINABLE
    query_head weights).

    `strict=False`: train.py's _save_checkpoint (see that module) excludes
    aggregator.*/camera_head.*/dense_head.* from what it saves entirely --
    those are frozen and always reloadable from the original VGGT-Omega
    checkpoint, so saving them into every training checkpoint was pure
    waste (the aggregator alone is a ~1B-parameter model). A plain `strict`
    load_state_dict against such a checkpoint would fail on those NOW-
    EXPECTED missing keys, mistaking "deliberately not saved" for
    "corrupted checkpoint" -- this function is the single place every
    caller (debug_eval.py, eval.py, visualize.py; train.py has its own
    equivalent via _load_compatible_model_state, which also tolerates a
    couple of older obsolete keys train.py's resume path needs to handle)
    should use to load a query_tracker_step*.pt checkpoint, rather than
    calling model.load_state_dict directly and re-deriving this allow-list.

    "query_head.depth_fusion." is tolerated in EITHER direction (missing
    from the checkpoint, e.g. loading a pre-depth-fusion checkpoint into a
    use_dense_head_for_masks=True model; or unexpected in the checkpoint,
    e.g. loading a depth-fusion checkpoint into a model built WITHOUT
    --use-dense-head-for-masks) -- the latter case would otherwise raise
    here rather than silently dropping the weights, which is safer than
    train.py's tolerant path but still worth avoiding: if this raises with
    depth_fusion keys in "unexpected", the fix is passing
    --use-dense-head-for-masks to whatever CLI called this (see
    visualize.py's flag of the same name), not a real checkpoint mismatch.

    Returns the raw loaded checkpoint dict (e.g. for reading "step").
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    allowed_prefixes = _FROZEN_SUBMODULE_PREFIXES + ("query_head.depth_fusion.",)
    unexpected = [
        key for key in incompatible.unexpected_keys if not key.startswith(allowed_prefixes)
    ]
    missing = [
        key for key in incompatible.missing_keys if not key.startswith(allowed_prefixes)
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

