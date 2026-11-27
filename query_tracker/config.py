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
    num_queries: int  # Number of learned object-tracking query slots (20). This task is binary object SELECTION with typically 1-3 real objects per clip, so a large query count means most slots need to learn "no object" every step, a heavy class imbalance directly implicated in the original class_head collapse (see criterion.py's "NO CLASSIFICATION LOSS" section). NOTE: `q.weight` does not warm-start from VidEoMT's checkpoint at this query count (VidEoMT's checkpoint has a 200x query_dim embedding table, shape-mismatched against this one) -- load_query_head_warmstart already skips shape-mismatched keys with a warning (see query_tracker.py), so `q`/`query_updater`'s query-count-dependent behavior trains from random init while `blocks`/`norm` (still warm-startable, box_head has no VidEoMT counterpart at all) are unaffected.
    l2_depth: int  # Number of L2 (query-refinement) transformer blocks appended after the frozen aggregator (4, VidEoMT default -- see query_tracker/layers.py).
    classifier_hidden_dim: int  # Hidden dim of QueryHead.class_head's MLP (256). See query_head.py's module docstring for why this classifier is scoped differently from a free-floating classifier -- it's conditioned on box-derived stats (including a learned objectness scalar) specifically so it can't collapse to a constant no-object prediction independently of the (reliably-trained) box branch.
    track_class_hidden_dim: int  # Width of TrackClassHead's temporal transformer (64). Deliberately narrow: measured effective sample size is ~2838 videos (7054 tracks, but 2.49 tracks share each video and correlate strongly within it) -- see track_class_head.py's "WHY SO SMALL".
    track_class_layers: int  # TrackClassHead transformer depth (2). Same small-data reasoning as track_class_hidden_dim.
    track_class_heads: int  # TrackClassHead attention heads (4, i.e. 16-dim per head at width 64).
    track_class_dropout: float  # Dropout inside TrackClassHead's transformer (0.1).
    track_class_max_frames: int  # Longest frame span TrackClassHead's learned position embeddings cover (64). Inference tracks longer than this must be subsampled -- see track_class_head.py's subsample_frame_indices.


@dataclasses.dataclass
class DataConfig:
    num_frames: int  # Frames sampled per clip (5). Shorter clips are upsampled by resampling frames, longer clips are downsampled to a contiguous window -- see ytvis_dataloader.sample_frame_indices.
    image_resolution: int  # Target resolution passed to compute_target_shape when resizing frames (512, matches VGGT-Omega's released checkpoint training resolution).
    resize_mode: str  # "balanced" (keep total patch count ~constant regardless of aspect ratio) or "max_size" (resize longest side to image_resolution) -- see vggt_omega/utils/load_fn.py.
    num_workers: int  # DataLoader worker processes for parallel frame decoding/resizing (4).


@dataclasses.dataclass
class MatcherConfig:
    cost_bbox: float  # Relative weight of the L1 box-coordinate matching cost (5.0, standard DETR default). See consistent_matcher.py/matcher.py's module docstrings for the full box-conversion history: this replaces cost_mask/cost_dice from the pre-box-regression mask-based matcher.
    cost_giou: float  # Relative weight of the GIoU matching cost (2.0, standard DETR default) -- complements cost_bbox with a scale-invariant overlap term, since L1 alone is scale-sensitive (a fixed pixel offset matters more for a small box than a large one).


@dataclasses.dataclass
class CriterionConfig:
    loss_bbox_weight: float  # Relative weight of the L1 box-coordinate loss for matched queries (20.0). Originally set to 5.0 (standard DETR default) when box regression was first implemented, chosen independently of the mask-era config since L1+GIoU is a structurally different loss shape than the mask era's BCE+dice (not an obvious like-for-like weight port). Raised to 20.0 after comparing AGGREGATE localization-vs-classification weight ratios against the validated mask-era config: mask era was loss_mask(20)+loss_dice(5)=25 localization vs. loss_class(20)+loss_empty_mask(5)+loss_empty_mask_peak(5)=30 classification (~1:1.2, roughly balanced), while loss_bbox(5)+loss_giou(2)=7 vs. the now-30.0 loss_class_weight (see that field's docstring) was ~1:4.3 -- much more classification-dominated than the mask era ever was. Given rolling matched-query IoU (the metric loss_bbox/loss_giou directly drive) was flat-to-declining over a real ~18000-iteration run at the old 5.0/2.0 weights, an under-weighted localization term relative to classification is a plausible contributor worth correcting alongside the loss_class_weight fix, not just in isolation. Kept the 2.5:1 bbox:giou internal ratio (DETR's standard proportion between the two) while scaling both up: 20.0/8.0 lands aggregate localization at 28.0, close to the mask era's ~25.
    loss_giou_weight: float  # Relative weight of the GIoU loss for matched queries (8.0). See loss_bbox_weight's docstring for the full reasoning -- raised from the original DETR-default 2.0 alongside loss_bbox_weight, preserving their 2.5:1 ratio, to restore aggregate localization-vs-classification balance closer to the validated mask-era config.
    loss_objectness_weight: float  # Relative weight of loss_objectness, the per-frame per-query BCE occupancy loss on box_head's objectness_logit (30.0). Replaces the former loss_class_weight, carried over at the same value because this term inherits the SAME job that weight was tuned for: empty-query suppression. That tuning history is worth preserving -- the mask era applied loss_class(20.0) + loss_empty_mask(5.0) + loss_empty_mask_peak(5.0) = 30.0 of combined "no object here" pressure, and a real ~18000-iteration run at 20.0 showed unmatched-query scores oscillating 0.30-0.46 with frac>keep_threshold bouncing 18-45% and no improving trend (under-suppressed false positives), which 30.0 was chosen to correct. NOTE this weight scales BOTH the matched and unmatched terms together; class_eos_coef is the finer-grained knob for their relative balance.
    loss_track_class_weight: float  # Relative weight of loss_track_class, the per-TRACK reconstructability BCE (5.0). Deliberately much lower than loss_objectness_weight despite being the "real" task: it is normalized per-track (mean over matched tracks) rather than per-query-frame, so its raw magnitude is already on a comparable scale without a large multiplier, and it is near-balanced (~3753 accepted : 3301 rejected) so it needs none of the imbalance-compensating pressure loss_objectness does. Also, in the intended PHASE 2 setup this is the ONLY unfrozen loss (box/objectness branches frozen -- see train.py's --freeze-mask-branch), so its weight relative to the others matters only in a joint-training configuration.
    class_eos_coef: float  # Relative weight applied to UNMATCHED queries' contribution to loss_objectness (1.0). NOTE: this is NOT the same knob as original DETR's eos_coef (typically ~0.1) despite the similar name/role -- DETR's down-weighting exists because ITS no-object term is an unnormalized part of one shared cross-entropy sum dominated by sheer no-object count. Here, matched and unmatched terms are already SEPARATELY normalized (loss_objectness divides by num_masks/num_empty_masks respectively) BEFORE class_eos_coef is applied, so the count-imbalance problem DETR's 0.1 addresses is already solved by that normalization -- class_eos_coef here is purely a relative-importance knob between two already-imbalance-corrected terms. Confirmed empirically: lowering this to 0.1 (naively porting DETR's convention) made a real training run's false-positive rate on unmatched queries go from 18-45% to 100% within ~7000 iterations (classifier_score mean jumped from ~0.3-0.46 to ~0.90-0.92) -- i.e. the opposite of the intended effect, since it REDUCED background-suppression pressure rather than increasing it. Restored to 1.0. If elevated false-positive rate needs addressing again, INCREASE this value (not decrease), or address it via loss_objectness_weight/keep_threshold/architecture instead. See loss_objectness' docstring.
    losses: list[str]  # Which loss terms to compute: subset of {"boxes", "objectness", "track_class"}. Defaults to ["boxes", "objectness"] -- PHASE 1 (box regression + occupancy, no TrackClassHead in the loop). Phase 2 adds "track_class" and normally freezes the rest (see train.py). "labels" was renamed to "objectness" and narrowed in meaning during the per-frame-class_head removal (see query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY"); loss_temporal_consistency and its "temporal" option were removed earlier in the mask-to-box conversion.


@dataclasses.dataclass
class OptimConfig:
    base_lr: float  # Peak learning rate after warmup (1e-4, VidEoMT default).
    finetune_lr: float  # Peak LR for model-only fine-tuning from --finetune-checkpoint (1e-5). Fine-tuning deliberately starts with fresh optimizer moments and a fresh short schedule rather than restoring the nearly-zero terminal LR from a completed run.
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
    videomt_checkpoint_path: str  # Optional path to a trimmed VidEoMT checkpoint to warm-start QueryHead's L2 blocks/norm (QueryTracker's `query_head_checkpoint_path`) -- box_head/class_head have no VidEoMT counterpart and always train from random init regardless. Empty string disables warm-starting entirely (QueryHead trains from random init).
    effective_batch_size: int  # Videos accumulated per optimizer.step() via gradient accumulation (8, VidEoMT default) -- see train.py's module docstring for why this is accumulation, not true batching, and the two-pass normalization this requires.
    max_iters: int  # Total optimizer steps (60000, VidEoMT default).
    finetune_iters: int  # Optimizer steps for --finetune-checkpoint mode (15000): model weights are restored, but step starts at zero with a fresh optimizer and scheduler using OptimConfig.finetune_lr.
    log_every: int  # Print a training-progress log line every this many iterations (20).
    checkpoint_every: int  # Save a checkpoint every this many iterations (1000). 0 disables periodic checkpointing (a final checkpoint is still saved at the end of training).
    eval_every: int  # Run a full eval pass over test_root_path every this many iterations (1000). 0 disables periodic eval (only a final eval still runs after training completes).
    device: str  # torch device string ("cuda").


@dataclasses.dataclass
class EvalConfig:
    keep_threshold: float  # Threshold (0.5) applied to BOTH of the two separate keep decisions, which answer different questions: (a) per-window OCCUPANCY, box_head's objectness sigmoid averaged over the window (postprocess.py's objectness_scores), gating which queries become candidate detections; and (b) per-track RECONSTRUCTABILITY, TrackClassHead's verdict on a fully assembled track (see utils/visualize.py's _score_tracks), gating which tracks are actually kept/exported. They share this one knob for simplicity; if they ever need to diverge, split this into two config fields rather than reusing one value for two semantics. See query_head.py's "OBJECTNESS, NOT RECONSTRUCTABILITY".
    category_id: int  # The "labels"/category_id value assigned to every kept detection (1). MUST match the real category_id used in the dataset's annotations.json (standard YTVIS/COCO convention: 1-indexed) -- YTVOSeval matches detections to ground truth PER CATEGORY, so a mismatch here silently produces AP=0.0000 regardless of prediction quality. This was the actual root cause of AP staying at exactly 0.0000 throughout an extensive class-collapse investigation (see memory), independent of every training-time fix attempted -- see eval.py's and postprocess.py's module docstrings for the full investigation.
    nms_iou_threshold: float  # Greedy box-NMS IoU threshold (see postprocess.py's box_nms/module docstring) applied to keep_threshold-filtered detections (0.5) -- suppresses near-duplicate detections independently claiming the same real object, regardless of what scores them.
    min_box_area: float  # Minimum box area (normalized [0,1] coordinate units -- width*height as a fraction of the frame) for a kept detection to survive, applied before box_nms (see postprocess.py's module docstring). 0 disables filtering entirely.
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

