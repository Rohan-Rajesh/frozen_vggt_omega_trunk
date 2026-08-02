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
    aux_loss_weight: float  # Relative weight applied to EVERY loss term (loss_ce/loss_mask/loss_dice) for EVERY intermediate L2 block's deep-supervision prediction (1.0, matches the final layer's own weights -- Mask2Former/EoMT convention). Only used while mask annealing is enabled (see MaskAnnealingConfig) -- QueryHead produces no aux_outputs once every block's P_mask has decayed to 0.
    eos_coef: float  # Static alpha_t weight for the no-object class in FOCAL loss (0.05) -- loss_ce is focal loss (Lin et al.) on LogitNorm'd logits, not plain eos_coef-weighted CE; see criterion.py's module docstring for why LogitNorm alone (bounds magnitude, prevents saturation) was insufficient to prevent class_head collapse under this task's severe (~150:1) no-object:real-class query imbalance, and CriterionConfig.focal_gamma for the other focal-loss knob.
    logit_norm_temperature: float  # LogitNorm's temperature (Wei et al., ICML 2022) -- class_logits are rescaled to a FIXED NORM of 1/temperature (logits / (||logits|| * temperature)) before loss_ce's focal-loss call, decoupling logit DIRECTION (what the loss trains) from MAGNITUDE (which plain softmax CE has no mechanism to bound -- see criterion.py's module docstring for the saturation symptom this was added to fix). CRITICAL for a 2-class (num_classes=1 + no-object) head: smaller temperature -> larger FIXED post-normalization norm -> the 2-logit softmax gap gets amplified enormously (e.g. temperature=0.04 forces every normalized vector to norm 25, which saturates a 2-class softmax to exactly 0.0/1.0 for almost ANY nonzero raw logit direction). 0.04 (Wei et al.'s reported best value for CIFAR/ImageNet's MANY-class setting) was tried first and silently saturated loss_ce's actual training signal for an entire 60k-iteration run -- confirmed via real_class_prob computed on POST-LogitNorm logits reading exactly 0.0000 for every query, even though the (pre-LogitNorm) raw logits looked healthy and small. Raised to 1.0 (near-"no normalization" while still bounding runaway magnitude growth) after that finding -- see the class-collapse investigation in memory.
    focal_gamma: float  # Focal loss's focusing parameter (2.0, RetinaNet's standard default) -- controls how strongly ALREADY-confident predictions (correct or not) get down-weighted; (1-p_t)^gamma, so gamma=0 reduces to plain alpha-weighted CE, larger gamma focuses training more aggressively on hard/low-confidence examples.
    losses: list[str]  # Which loss terms to compute: subset of {"labels", "masks"} (both, by default).
    num_points: int  # Points sampled per mask for the point-sampled BCE/dice losses (12544, same convention as MatcherConfig.num_points but a separate knob since they're conceptually independent).
    oversample_ratio: float  # Uncertainty-guided sampling: how many candidate points to oversample before keeping the most uncertain ones (3.0 = 3x num_points candidates, VidEoMT default).
    importance_sample_ratio: float  # Fraction of the final num_points that come from the most-uncertain candidates vs. fresh random points (0.75, VidEoMT default).


@dataclasses.dataclass
class MaskAnnealingConfig:
    enabled: bool  # Whether to use EoMT-style masked attention + deep supervision in QueryHead's L2 blocks at all (True). False reproduces the pre-annealing behavior exactly (plain self-attention, no aux_outputs, no per-block mask-head calls).
    poly_power: float  # Polynomial decay power for each block's P_mask schedule (0.9, matches VidEoMT/EoMT's AttentionMaskAnnealingHook).
    start_iters: list[int]  # Per-L2-block iteration at which that block's P_mask begins decaying from 1.0 (len must equal model.l2_depth). Staggered increasing so EARLIER blocks start (and finish) annealing first, per EoMT's "decaying starting from early blocks" schedule -- see the mask-annealing design notes in memory.
    end_iters: list[int]  # Per-L2-block iteration at which that block's P_mask reaches 0.0 (masking fully retired for that block). len must equal model.l2_depth; must be >= the corresponding start_iters entry.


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
    mask_annealing: MaskAnnealingConfig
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
        mask_annealing=MaskAnnealingConfig(**raw["mask_annealing"]),
        optim=OptimConfig(**raw["optim"]),
        train=TrainConfig(**raw["train"]),
        eval=EvalConfig(**raw["eval"]),
    )


CONFIG = load_config(os.environ.get("QUERY_TRACKER_CONFIG", _DEFAULT_CONFIG_PATH))

