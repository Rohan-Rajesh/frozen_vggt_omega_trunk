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
    num_queries: int  # Number of learned object-tracking query slots. Lowered from VidEoMT's default of 200 to 20 -- this task is binary object SELECTION with typically 1-3 real objects per clip, so 200 slots meant ~197-199 needed to learn "no object" every step, a ~150:1+ imbalance that was directly implicated in BOTH the original class_head collapse (see criterion.py's "NO CLASSIFICATION LOSS" section) and the mask-only architecture's own background-hallucination problem (debug_eval.py showed 100+ confident false-positive detections per video on a real checkpoint, including on videos with 0 GT tracks -- see criterion.py's "FIXED K WASN'T ENOUGH EITHER" section). Dropping to 20 shrinks that imbalance ~10x and directly reduces how many chances a hallucination has to survive keep_threshold per video, independent of and complementary to the loss-side fixes. NOTE: this breaks warm-starting for `q.weight` specifically (VidEoMT's checkpoint has a 200x query_dim embedding table, shape-mismatched against a 20x query_dim one) -- load_query_head_warmstart already skips shape-mismatched keys with a warning (see query_tracker.py), so `q`/`query_updater`'s query-count-dependent behavior trains from random init while every other warm-startable submodule (blocks, mask_head, upscale, norm) is unaffected.
    l2_depth: int  # Number of L2 (query-refinement) transformer blocks appended after the frozen aggregator (4, VidEoMT default -- see query_tracker/layers.py).
    classifier_hidden_dim: int  # Hidden dim of QueryHead.class_head's MLP (256). See query_head.py's module docstring for why this classifier is scoped differently from the original (removed) class_head -- it's conditioned on mask-derived stats specifically so it can't collapse to a constant no-object prediction independently of the (reliably-trained) mask branch.


@dataclasses.dataclass
class DataConfig:
    num_frames: int  # Frames sampled per clip (5). Shorter clips are upsampled by resampling frames, longer clips are downsampled to a contiguous window -- see ytvis_dataloader.sample_frame_indices.
    image_resolution: int  # Target resolution passed to compute_target_shape when resizing frames (512, matches VGGT-Omega's released checkpoint training resolution).
    resize_mode: str  # "balanced" (keep total patch count ~constant regardless of aspect ratio) or "max_size" (resize longest side to image_resolution) -- see vggt_omega/utils/load_fn.py.
    num_workers: int  # DataLoader worker processes for parallel frame decoding/resizing (4).


@dataclasses.dataclass
class MatcherConfig:
    cost_mask: float  # Relative weight of the point-sampled sigmoid BCE mask cost (20.0). No cost_class -- there is no class_head/classification cost in this model at all, see query_head.py's module docstring.
    cost_dice: float  # Relative weight of the point-sampled dice mask cost (1.0).
    num_points: int  # Random points sampled per mask when computing matching cost (12544 = 112^2, VidEoMT default) -- cheaper than a dense per-pixel cost.


@dataclasses.dataclass
class CriterionConfig:
    loss_mask_weight: float  # Relative weight of the point-sampled mask BCE loss (20.0).
    loss_dice_weight: float  # Relative weight of the point-sampled mask dice loss (1.0).
    loss_empty_mask_weight: float  # Relative weight of the plain (non-point-sampled) BCE-toward-all-zero loss applied to UNMATCHED queries (5.0). Originally set to 20.0 (matching loss_mask_weight) after a real run showed 74-99.5% of unmatched queries clearing keep_threshold at inference, fully explaining AP=0.000 despite excellent matched-query IoU -- see criterion.py's module docstring ("EMPTY-MASK SUPERVISION"). That DID fix the false-positive rate (frac>keep_threshold dropped to 0.01-0.05), but a subsequent 14000+-iteration run (iter 12000->26000) showed output_queries' shared/per_query ratio plateau at an elevated 4.4-6.25x (healthy range: 0.07-0.3x) WHILE matched-query IoU visibly degraded over the same window (0.78-0.94 -> 0.02-0.50) -- consistent with pushing ~198/200 queries toward the SAME target every step giving the model a cheap shortcut (collapse those queries toward a shared "unmatched slot" representation) that was starting to bleed into and degrade the real per-query signal from the 1-3 matched queries. Lowered to 5.0 to reduce that pressure while still suppressing false positives. If shared/per_query ratio and matched-query IoU both improve, this was the right lever; if not, the empty-mask mechanism itself (not just its weight) needs rethinking. See the class-collapse investigation in memory.
    loss_empty_mask_peak_weight: float  # Relative weight of the top-k-peak BCE-toward-zero loss applied to UNMATCHED queries (5.0, matches loss_empty_mask_weight -- see that field's docstring for why both were lowered from 20.0). Added after loss_empty_mask ALONE proved insufficient: its whole-mask mean BCE converged to ~0 while unmatched queries kept a small, sharp, confidently-foreground blob that a mean over many correct background pixels can't see, but mask_confidence_scores (a mean over only the thresholded foreground region) scores highly -- see criterion.py's module docstring ("MEAN-BCE ALONE WASN'T ENOUGH") for the full investigation.
    empty_mask_peak_k: int  # MINIMUM number of highest-per-pixel-loss pixels averaged per unmatched query for loss_empty_mask_peak (50) -- a floor, not a fixed ceiling; see empty_mask_peak_k_fraction below and top_k_peak_ce_loss's module docstring ("FIXED K WASN'T ENOUGH EITHER") for why a fixed k alone let large confident blobs dilute past it.
    empty_mask_peak_k_fraction: float  # Fraction of an unmatched query's OWN foreground pixel count (pixels above CONFIG.eval.mask_threshold) that loss_empty_mask_peak penalizes (0.1) -- so k scales with each query's own blob size (k_i = max(empty_mask_peak_k, ceil(this * fg_pixel_count_i))) instead of being a fixed pixel budget that large blobs can dilute past. Added after a real 55k-iteration checkpoint kept 100+ background-hallucinated detections per video (including on a video with 0 GT tracks) at 500-68000 total foreground pixels each, well past the old fixed k=50 -- see criterion.py's module docstring for the full investigation.
    loss_class_weight: float  # Relative weight of loss_class, the binary (real-object vs no-object) BCE loss for QueryHead.class_head (20.0, matches loss_mask_weight's scale). See query_head.py's module docstring for why this classifier is expected to avoid the original class_head's collapse-to-constant failure mode: it's conditioned on mask-derived stats (mask_confidence_score/area/max_prob) that the mask branch already trains reliably, not an independent free-floating prediction. Originally 2.0 -- raised after a real run showed frac_above_keep_threshold pinned at EXACTLY 1.0000 for unmatched queries at iter 9000-9080 despite a nonzero loss_class: with grad_clip_max_norm=0.1 clipping the TOTAL gradient across all loss terms, loss_class's raw gradient (already the smallest weighted term at 2.0, competing against loss_mask_weight=20.0/loss_dice_weight=1.0-scale terms plus deep-supervision aux losses) was likely being squeezed out almost entirely before it could move the classifier's no-object direction. Raised to compete on equal footing with loss_mask under the shared clip -- also see loss_labels' docstring for a separate, real normalization bug fixed in the same investigation (loss_class was silently ~T=5x too large due to summing over frames instead of averaging first, breaking the num_masks/num_empty_masks convention every other loss uses -- fixed alongside this weight change, so if frac_above_keep_threshold improves it's unclear yet which fix mattered more without an ablation).
    class_eos_coef: float  # Relative weight applied to UNMATCHED queries' contribution to loss_class (1.0). Unlike the original 0.1 VidEoMT-style setting, 1.0 gives the separately normalized matched and unmatched groups equal aggregate weight; this is needed here because real runs with 0.5 still left roughly 32-53% of unmatched queries above the inference keep threshold after 27k steps.
    aux_loss_weight: float  # Relative weight applied to EVERY loss term (loss_mask/loss_dice/loss_empty_mask/loss_empty_mask_peak/loss_class) for EVERY intermediate L2 block's deep-supervision prediction (1.0, matches the final layer's own weights -- Mask2Former/EoMT convention). Only used while mask annealing is enabled (see MaskAnnealingConfig) -- QueryHead produces no aux_outputs once every block's P_mask has decayed to 0. Deliberately NOT applied to loss_temporal_consistency, which is final-layer-only -- see criterion.py's default_weight_dict.
    losses: list[str]  # Which loss terms to compute: subset of {"masks", "labels", "temporal"} (["masks", "labels"] by default -- "temporal" is opt-in, see loss_temporal_consistency_weight below and criterion.py's module docstring, "TEMPORAL CONSISTENCY", for why it's not on by default: it requires QueryTracker(compute_geometry=True) and train.py to attach per-frame depth/extrinsics/intrinsics to targets, an extra setup step most callers don't need).
    num_points: int  # Points sampled per mask for the point-sampled BCE/dice losses (12544, same convention as MatcherConfig.num_points but a separate knob since they're conceptually independent).
    oversample_ratio: float  # Uncertainty-guided sampling: how many candidate points to oversample before keeping the most uncertain ones (3.0 = 3x num_points candidates, VidEoMT default).
    importance_sample_ratio: float  # Fraction of the final num_points that come from the most-uncertain candidates vs. fresh random points (0.75, VidEoMT default).
    loss_temporal_consistency_weight: float  # Relative weight of loss_temporal_consistency, the adjacent-frame (t vs t-1) geometric mask-warp consistency loss for matched queries (1.0). Added after real inference video showed masks jittering/changing shape every frame despite healthy per-frame loss_mask/loss_dice convergence -- see criterion.py's module docstring, "TEMPORAL CONSISTENCY", for the full mechanism (VGGT depth/pose-based warp, adjacent-frame pairing chosen over VidEoMT's viewpoint-diverse pairing since the observed failure is local flicker, not long-range/viewpoint drift). Only active if "temporal" is in `losses` AND the model was built with compute_geometry=True (see query_tracker.py) -- otherwise a harmless no-op (loss_temporal_consistency contributes exactly zero, see that method's docstring).
    temporal_depth_thresh: float  # Relative depth-agreement threshold for the covisibility test in loss_temporal_consistency (0.05, matches VidEoMT's mvc_depth_thresh default) -- a destination pixel's reprojected-into-source depth must agree with the source frame's own depth at that point within this fraction, or the pixel is excluded from the loss (occlusion/disocclusion between adjacent frames).
    temporal_min_covis_pixels: int  # Minimum covisible pixel count between frame t-1 and t (after the depth/in-bounds test above) for loss_temporal_consistency to bother computing a loss for that frame pair (50, matches VidEoMT's mvc_min_pixels default) -- skips near-fully-occluded/cut adjacent-frame pairs where the warp correspondence would be too sparse to be a meaningful supervision signal.


@dataclasses.dataclass
class MaskAnnealingConfig:
    enabled: bool  # Whether to use EoMT-style masked attention + deep supervision in QueryHead's L2 blocks at all (True). False reproduces the pre-annealing behavior exactly (plain self-attention, no aux_outputs, no per-block mask-head calls).
    poly_power: float  # Polynomial decay power for each block's P_mask schedule (0.9, matches VidEoMT/EoMT's AttentionMaskAnnealingHook).
    start_iters: list[int]  # Per-L2-block iteration at which that block's P_mask begins decaying from 1.0 (len must equal model.l2_depth). Staggered increasing so EARLIER blocks start (and finish) annealing first, per EoMT's "decaying starting from early blocks" schedule -- see the mask-annealing design notes in memory.
    end_iters: list[int]  # Per-L2-block iteration at which that block's P_mask reaches 0.0 (masking fully retired for that block). len must equal model.l2_depth; must be >= the corresponding start_iters entry.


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
    videomt_checkpoint_path: str  # Optional path to a trimmed VidEoMT checkpoint to warm-start QueryHead's L2 blocks/queries/query_updater/mask_head/upscale (QueryTracker's `query_head_checkpoint_path`). Empty string disables warm-starting (QueryHead trains from random init).
    effective_batch_size: int  # Videos accumulated per optimizer.step() via gradient accumulation (8, VidEoMT default) -- see train.py's module docstring for why this is accumulation, not true batching, and the two-pass normalization this requires.
    max_iters: int  # Total optimizer steps (60000, VidEoMT default).
    finetune_iters: int  # Optimizer steps for --finetune-checkpoint mode (15000): model weights are restored, but step starts at zero with a fresh optimizer and scheduler using OptimConfig.finetune_lr.
    log_every: int  # Print a training-progress log line every this many iterations (20).
    checkpoint_every: int  # Save a checkpoint every this many iterations (1000). 0 disables periodic checkpointing (a final checkpoint is still saved at the end of training).
    eval_every: int  # Run a full eval pass over test_root_path every this many iterations (1000). 0 disables periodic eval (only a final eval still runs after training completes).
    device: str  # torch device string ("cuda").


@dataclasses.dataclass
class EvalConfig:
    mask_threshold: float  # Sigmoid probability threshold for a foreground pixel when postprocessing predicted masks (0.5).
    keep_threshold: float  # Classifier probability (QueryHead.class_head's sigmoid output, see postprocess.py's classifier_scores) above which a query is kept as a detection (0.5). Previously gated on mask_confidence_scores directly (no classifier) -- see query_head.py's/criterion.py's module docstrings for why a classifier was reintroduced, scoped differently from the original (removed) class_head so it can't repeat that collapse. mask_confidence_scores is still computed (it's one of the classifier's own input features) but no longer used for the keep decision itself.
    category_id: int  # The "labels"/category_id value assigned to every kept detection (1). MUST match the real category_id used in the dataset's annotations.json (standard YTVIS/COCO convention: 1-indexed) -- YTVOSeval matches detections to ground truth PER CATEGORY, so a mismatch here silently produces AP=0.0000 regardless of prediction quality. This was the actual root cause of AP staying at exactly 0.0000 throughout an extensive class-collapse investigation (see memory), independent of every training-time fix attempted -- see eval.py's and postprocess.py's module docstrings for the full investigation.
    nms_iou_threshold: float  # Greedy mask-NMS IoU threshold (see postprocess.py's mask_nms/module docstring "MASK NMS") applied to keep_threshold-filtered detections (0.5). Added after a real 55k-iteration checkpoint kept 183-196/200 queries per video via debug_eval.py -- mask_confidence_scores alone can't tell "the right object" from "a small internally-consistent fragment", so many queries independently land overlapping fragments of the same GT object, each individually clearing keep_threshold. NMS suppresses those near-duplicates at inference time, no retraining required.
    min_area_pixels: int  # Minimum total foreground pixel count (summed over all T frames) for a kept detection to survive, applied before mask_nms (see postprocess.py's module docstring "MIN-AREA FILTER"). Added after debug_eval.py showed NMS alone doesn't fix the dominant failure mode: a video with 0 GT tracks (pure background) still kept 100+ detections post-NMS, scores up to 0.97, all IoU=0.0000 -- unconditional background hallucination, not fragmentation, which NMS can't suppress. A keep_threshold sweep on that same run showed real and hallucinated detections are score-interleaved at the top of the range in every video (no clean separating threshold), but the worst hallucinations were almost all tiny (1-500px); min_area_pixels targets that directly. Does not fix the underlying scoring miscalibration, just trims the most obviously spurious tail.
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

