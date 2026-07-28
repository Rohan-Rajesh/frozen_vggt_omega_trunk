"""
Central config for query_tracker/, loaded from config.json at import time.

Every other module in this package does `from query_tracker.config import CONFIG`
and reads typed fields (e.g. `CONFIG.model.num_queries`) instead of
hardcoding defaults locally -- config.json is the single source of truth for
every tunable value currently used across query_tracker.py, query_head.py,
train.py, eval.py, optim.py, criterion.py, consistent_matcher.py, and
ytvis_dataloader.py.

To use a different config file, either edit config.json in place, or set the
QUERY_TRACKER_CONFIG environment variable to another JSON file's path before
importing anything from query_tracker (CONFIG is built once, at import time).
"""

import dataclasses
import json
import os

_DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


@dataclasses.dataclass
class ModelConfig:
    patch_size: int  # ViT/aggregator patch size in pixels. Must match the checkpoint (16 for released VGGT-Omega).
    embed_dim: int  # Aggregator's single-stream embed dim (1024 for VGGT-Omega-1B). QueryHead's vggt_dim input is 2x this (frame-block + inter-frame-block concat -- see vggt_omega/models/aggregator.py).
    query_dim: int  # QueryHead's internal embedding dim for queries/L2 blocks (1024, matches VidEoMT's checkpoint for warm-starting).
    query_num_heads: int  # Attention heads in QueryHead's L2 blocks (16, matches VidEoMT/aggregator convention of head_dim=64 at query_dim=1024).
    num_queries: int  # Number of learned object-tracking query slots (200, VidEoMT default). Fixed for the whole clip -- never grows/shrinks across frames.
    num_classes: int  # class_head output dim = real classes + 1 no-object class. 2 = 1 real class + no-object (this dataset forces every mask's label to 1, i.e. single-class detection).
    l2_depth: int  # Number of L2 (query-refinement) transformer blocks appended after the frozen aggregator (4, VidEoMT default -- see query_tracker/layers.py).


@dataclasses.dataclass
class DataConfig:
    num_frames: int  # Frames sampled per clip (5). Shorter clips are upsampled by resampling frames, longer clips are downsampled to a contiguous window -- see ytvis_dataloader.sample_frame_indices.
    image_resolution: int  # Target resolution passed to compute_target_shape when resizing frames (512, matches VGGT-Omega's released checkpoint training resolution).
    resize_mode: str  # "balanced" (keep total patch count ~constant regardless of aspect ratio) or "max_size" (resize longest side to image_resolution) -- see vggt_omega/utils/load_fn.py.
    num_workers: int  # DataLoader worker processes for parallel frame decoding/resizing (4).


@dataclasses.dataclass
class MatcherConfig:
    cost_class: float  # Relative weight of classification cost in the Hungarian matching cost matrix (1.0).
    cost_mask: float  # Relative weight of the point-sampled sigmoid BCE mask cost (1.0).
    cost_dice: float  # Relative weight of the point-sampled dice mask cost (1.0).
    num_points: int  # Random points sampled per mask when computing matching cost (12544 = 112^2, VidEoMT default) -- cheaper than a dense per-pixel cost.


@dataclasses.dataclass
class CriterionConfig:
    num_classes: int  # Real object categories, excluding no-object (1 -- must be consistent with model.num_classes = num_classes + 1).
    loss_ce_weight: float  # Relative weight of the classification CE loss in the total training loss (1.0).
    loss_mask_weight: float  # Relative weight of the point-sampled mask BCE loss (1.0).
    loss_dice_weight: float  # Relative weight of the point-sampled mask dice loss (1.0).
    eos_coef: float  # Classification loss weight for the no-object class (0.1, VidEoMT/DETR-family default) -- down-weights the very common "no object" case so it doesn't dominate the CE loss.
    losses: list[str]  # Which loss terms to compute: subset of {"labels", "masks"} (both, by default).
    num_points: int  # Points sampled per mask for the point-sampled BCE/dice losses (12544, same convention as MatcherConfig.num_points but a separate knob since they're conceptually independent).
    oversample_ratio: float  # Uncertainty-guided sampling: how many candidate points to oversample before keeping the most uncertain ones (3.0 = 3x num_points candidates, VidEoMT default).
    importance_sample_ratio: float  # Fraction of the final num_points that come from the most-uncertain candidates vs. fresh random points (0.75, VidEoMT default).


@dataclasses.dataclass
class OptimConfig:
    base_lr: float  # Peak learning rate after warmup (1e-4, VidEoMT default).
    weight_decay: float  # AdamW weight decay (0.05, VidEoMT default).
    llrd: float  # Layer-wise LR decay factor for the aggregator backbone (0.6) -- inert while the aggregator stays frozen (QueryTracker's default); see optim.py's module docstring for when this activates.
    warmup_steps_non_backbone: int  # Linear warmup length in steps for QueryHead params (500, VidEoMT default).
    warmup_steps_backbone: int  # Additional linear warmup steps for backbone params AFTER warmup_steps_non_backbone (1000) -- backbone stays frozen at lr=0 until warmup_steps_non_backbone, then warms up over this many more steps. Inert while the aggregator is frozen.
    poly_power: float  # Polynomial LR decay power after warmup (0.9, VidEoMT default).
    grad_clip_max_norm: float  # Max gradient norm for torch.nn.utils.clip_grad_norm_ (0.1, VidEoMT default).


@dataclasses.dataclass
class TrainConfig:
    train_root_path: str  # Dataset root for the TRAIN split (see query_tracker.py's docstring for the expected root_path/annotations.json + root_path/frames/<video_id>/ layout). Training always reads from this root.
    test_root_path: str  # Dataset root for the TEST/held-out split, same format/layout as train_root_path, just a different folder. Periodic in-training eval (see eval_every) always reads from this root, never train_root_path.
    vggt_checkpoint_path: str  # Path to a full VGGT-Omega checkpoint, for the frozen aggregator (QueryTracker's `checkpoint_path`).
    videomt_checkpoint_path: str  # Optional path to a trimmed VidEoMT checkpoint to warm-start QueryHead's L2 blocks/queries/query_updater/mask_head/upscale (QueryTracker's `query_head_checkpoint_path`). Empty string disables warm-starting (QueryHead trains from random init).
    effective_batch_size: int  # Videos accumulated per optimizer.step() via gradient accumulation (8, VidEoMT default) -- see train.py's module docstring for why this is accumulation, not true batching, and the two-pass normalization this requires.
    max_iters: int  # Total optimizer steps (60000, VidEoMT default).
    log_every: int  # Print a training-progress log line every this many iterations (20).
    checkpoint_every: int  # Save a checkpoint every this many iterations (1000). 0 disables periodic checkpointing (a final checkpoint is still saved at the end of training).
    eval_every: int  # Run a full eval pass over test_root_path every this many iterations (1000). 0 disables periodic eval (only a final eval still runs after training completes).
    device: str  # torch device string ("cuda").


@dataclasses.dataclass
class EvalConfig:
    mask_threshold: float  # Sigmoid probability threshold for a foreground pixel when postprocessing predicted masks (0.5).
    log_every: int  # Print an inference-progress log line every this many videos (5).
    device: str  # torch device string ("cuda").


@dataclasses.dataclass
class QueryTrackerConfig:
    model: ModelConfig
    data: DataConfig
    matcher: MatcherConfig
    criterion: CriterionConfig
    optim: OptimConfig
    train: TrainConfig
    eval: EvalConfig


def load_config(path: str = _DEFAULT_CONFIG_PATH) -> QueryTrackerConfig:
    with open(path) as f:
        raw = json.load(f)
    return QueryTrackerConfig(
        model=ModelConfig(**raw["model"]),
        data=DataConfig(**raw["data"]),
        matcher=MatcherConfig(**raw["matcher"]),
        criterion=CriterionConfig(**raw["criterion"]),
        optim=OptimConfig(**raw["optim"]),
        train=TrainConfig(**raw["train"]),
        eval=EvalConfig(**raw["eval"]),
    )


CONFIG = load_config(os.environ.get("QUERY_TRACKER_CONFIG", _DEFAULT_CONFIG_PATH))
