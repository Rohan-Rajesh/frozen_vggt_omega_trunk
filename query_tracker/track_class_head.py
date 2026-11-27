"""
Clip-level (whole-track) reconstructability classifier -- replaces the
per-frame class_head in query_head.py.

WHY CLIP-LEVEL, NOT PER-FRAME
-----------------------------------------------------------------------
query_head.py's StatsConditionedClassHead produces one logit per query PER
FRAME, and criterion.py's loss_labels supervised it with frame-aware
targets. But the annotation pipeline does not judge reconstructability
frame-by-frame: it watches an object across the whole clip and makes ONE
decision at the end (see utils/objects_jsonl.py -- "judge_accepted" vs
"judge_rejected"/"gated_out_step6" is a per-OBJECT verdict, not a
per-object-per-frame one). The per-frame formulation forced the model to
answer a question no single frame contains enough information to answer,
and postprocess.py's classifier_scores then collapsed those T independent
answers with a plain unweighted `.mean(dim=0)` -- a fixed, unlearned
aggregation. This module makes the aggregation explicit, learned, and
BIDIRECTIONAL (a frame late in the clip can inform the verdict about an
early frame, which a causal/online formulation cannot express).

The pipeline's own gate criteria are overwhelmingly geometric and
trajectory-shaped -- angular_span_deg, coverage_status, peripherality,
back_or_side_visible. Those are largely recoverable from a box trajectory
plus a presence pattern, which is why this head consumes COMPACT PER-FRAME
BOX FEATURES rather than the 1024-d query embedding (see
TRACK_FEATURE_DIM below). Appearance-dependent failure modes (glass,
mirrors, thin wire-like structure) are NOT captured by box geometry; an
appearance channel (a narrow projection of the query embedding,
concatenated here) is the intended first ablation if this geometry-only
version underperforms.

APPEARANCE: A NARROW RANDOM PROJECTION OF THE QUERY EMBEDDING
-----------------------------------------------------------------------
Geometry alone plateaus. Measured on the first long-span cache (4471
tracks, 64-frame strided spans): validation AUROC peaked at ~0.674 by step
400 and then DEGRADED to ~0.641 while training AUROC climbed to 0.788 --
fast saturation followed by memorisation, which is the signature of a
feature set that is too WEAK, not one that is too rich.

That is expected in hindsight: several real reconstructability failure
modes are invisible in a box trajectory by construction. Glass and mirrors,
thin wire-like structure, and featureless untextured surfaces all produce
perfectly ordinary boxes. The only place the model holds any notion of
WHAT an object is, is output_queries -- the query embedding the L2 blocks
compute by attending over patch tokens.

Feeding 1024 dims straight in would be hopeless at this sample size, so
the embedding is compressed to APPEARANCE_DIM via a FIXED RANDOM
projection (project_appearance), not a learned one. Two reasons:
  - A learned projection adds 1024*k parameters trained on 4.5k samples,
    which is exactly the memorisation risk the geometry-only run already
    demonstrated.
  - A random projection approximately preserves relative distances
    (Johnson-Lindenstrauss), so two visually different objects stay
    different in the compressed space, while the transformer downstream
    learns what to do with that -- with its own small parameter budget.
The projection is seeded and derived deterministically from the embedding
dimension, so the SAME projection is reproduced at cache-build time and at
inference without needing to ship it in the checkpoint.

DEPTH CONFIDENCE: THE PER-OBJECT SIGNAL GEOMETRY AND APPEARANCE LACK
-----------------------------------------------------------------------
Measured: geometry-only reached ~0.674 validation AUROC, and adding the
APPEARANCE channel above changed nothing (~0.67). That ablation was wired
correctly -- on a synthetic task whose label depended ONLY on appearance it
went 0.665 -> 1.000 -- so the conclusion is that the query embedding
carries no ADDITIONAL signal for this particular label, not that the
plumbing failed.

VGGT-Omega's DenseHead produces a per-pixel depth CONFIDENCE map
(predictions["depth_conf"]) that the query-tracker pipeline has never
consumed: QueryTracker builds only the Aggregator, so dense_head's weights
sit unused in the same checkpoint. Cropping that map to a track's own box
and summarising it gives something neither geometry nor appearance
provides:

  - It is genuinely PER-OBJECT. Pose features (the other obvious candidate)
    are per-FRAME and therefore identical for every track in a video, so a
    head can exploit them by predicting the video's base rate -- the same
    scene-level shortcut this module blocks by keeping tracks from
    attending to one another. Two objects in one clip get different depth
    confidence.
  - It targets the failure modes that are invisible in a box by
    construction: glass, mirrors, thin wire-like structure, motion blur and
    untextured surfaces all yield perfectly ordinary boxes while the
    geometry underneath them is unreliable -- which is close to a
    restatement of what makes an object hard to reconstruct.

The cost is that DenseHead is a DPT-style multi-scale decoder, so running
it is not free. That is affordable only because it happens ONCE per video
at cache-build time (utils/build_track_cache.py), not per training step --
the objection that killed an earlier depth-fusion attempt (see
query_head.py's "BOX REGRESSION, NOT MASK PREDICTION") does not apply to
the cached path.

WHY SO SMALL
-----------------------------------------------------------------------
Measured on the real pipeline output (utils/diagnose_gt_track_counts.py
over both dataset sources): 7054 surviving GT tracks across 2838 videos,
split 3753 accepted / 3301 rejected. Two consequences drive this module's
size:

  - Tracks are NOT independent: 2.49 tracks share each video (same scene,
    lighting, renderer, camera path), and a poorly-covered orbit tends to
    make EVERY object in that clip hard. Effective sample size for
    generalization is closer to the 2838 video count than the 7054 track
    count.
  - The two dataset sources are trivially distinguishable (synthetic
    renders vs real egocentric video) and have different accepted base
    rates, so a high-capacity head has an easy shortcut: predict the
    SOURCE and exploit its base rate. Capacity is kept low specifically to
    make that shortcut less reachable than the real signal.

Hence: ~2 layers, width 64, which lands in the tens-of-thousands of
parameters -- roughly an order of magnitude below the effective sample
count rather than far above it.

The severe no-object:real-class imbalance that historically collapsed a
free-floating classifier (see criterion.py's "NO CLASSIFICATION LOSS")
does NOT apply at this granularity: per-TRACK, the accepted:rejected split
is ~1:0.9. That imbalance lived in the per-query-per-frame formulation
(mostly-background query slots), which this module removes by construction
-- it only ever scores MATCHED tracks, never empty query slots. Empty-slot
suppression remains box_head's objectness_logit's job (see
query_head.py's box_stats_for_classifier).
"""

import torch
import torch.nn as nn

from query_tracker.config import CONFIG
from query_tracker.ytvis_dataloader import ABSENT_BOX_SENTINEL

# Per-frame GEOMETRIC feature count produced by track_features_from_boxes:
# objectness, cx, cy, w, h, area, aspect_ratio, present.
TRACK_FEATURE_DIM = 8

# Width of the optional APPEARANCE channel appended to those 8 (see
# "APPEARANCE" in the module docstring). Deliberately tiny relative to the
# 1024-d query embedding it summarises: with ~4.5k cached tracks, the
# geometry-only head already overfits within ~400 steps, so a wide
# appearance input would memorise rather than generalise. The projection
# itself is FROZEN random (see project_appearance) -- it is a random
# projection, not a learned one.
APPEARANCE_DIM = 8

# Per-frame DEPTH-CONFIDENCE feature count (see depth_conf_features and the
# "DEPTH CONFIDENCE" section of this module's docstring): mean, min,
# bottom-10% mean, and std of VGGT-Omega's depth_conf inside the track's own
# box. Four summary statistics rather than one because the informative
# pattern is usually a REGION of low confidence (a glass panel, a thin
# strut) that a plain mean washes out -- min and the bottom-decile mean
# retain it, while mean and std describe the rest of the box.
DEPTH_CONF_DIM = 4


def project_appearance(
    output_queries: torch.Tensor, out_dim: int = APPEARANCE_DIM, seed: int = 0,
) -> torch.Tensor:
    """output_queries: (..., query_dim). Returns (..., out_dim): a fixed
    random projection of the query embedding, L2-normalised first.

    Normalising before projecting matters -- output_queries' raw SCALE
    drifts substantially across frames and clips (this codebase has a
    documented case of its norm growing ~30x over 9460 iterations before
    the query-stream LayerNorm fix, see query_head.py's self.norm). Feeding
    unnormalised magnitudes would let the head key on that drift rather
    than on what the object looks like. Direction is the part that carries
    appearance.

    The projection matrix is regenerated deterministically from (seed,
    query_dim, out_dim) rather than stored, so cache-building and inference
    agree without the matrix having to live in a checkpoint. Changing the
    seed or either dimension invalidates an existing cache.
    """
    query_dim = output_queries.shape[-1]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(query_dim, out_dim, generator=generator) / (query_dim ** 0.5)
    matrix = matrix.to(output_queries.device, output_queries.dtype)
    normalized = torch.nn.functional.normalize(output_queries, dim=-1)
    return normalized @ matrix


def depth_conf_features(
    depth_conf: torch.Tensor, boxes_cxcywh: torch.Tensor, present: torch.Tensor,
) -> torch.Tensor:
    """Summarise depth confidence inside each track's box.

    Args:
        depth_conf: (T, H, W) VGGT-Omega depth confidence for these frames.
            DenseHead emits 1 + exp(logit), so values are >= 1 and
            unbounded above.
        boxes_cxcywh: (T, N, 4) per-track boxes in [0,1] normalised
            (cx, cy, w, h).
        present: (T, N) bool.

    Returns:
        (T, N, DEPTH_CONF_DIM): [mean, min, bottom-10% mean, std] of the
        confidence inside each box, log1p-compressed, zeroed where absent.

    log1p is applied because depth_conf is an exponential (1 + exp(x)) and
    so spans orders of magnitude -- feeding it raw would let a handful of
    very high-confidence pixels dominate the input scale, which is the kind
    of thing the small head would then have to spend capacity undoing.

    A box covering fewer than one pixel after rounding yields zeros rather
    than an error: degenerate boxes exist (see postprocess.py's
    min_box_area filter, which is explicitly a safety net rather than a
    guarantee) and a whole cache build should not die on one.
    """
    num_frames, num_tracks = present.shape
    out = torch.zeros(num_frames, num_tracks, DEPTH_CONF_DIM,
                      device=depth_conf.device, dtype=depth_conf.dtype)
    height, width = depth_conf.shape[-2:]

    for t in range(num_frames):
        if not present[t].any():
            continue
        conf_t = torch.log1p(depth_conf[t])
        for n in torch.nonzero(present[t], as_tuple=True)[0].tolist():
            cx, cy, w, h = boxes_cxcywh[t, n].tolist()
            x1 = max(0, min(width, int(round((cx - w / 2) * width))))
            x2 = max(0, min(width, int(round((cx + w / 2) * width))))
            y1 = max(0, min(height, int(round((cy - h / 2) * height))))
            y2 = max(0, min(height, int(round((cy + h / 2) * height))))
            if x2 <= x1 or y2 <= y1:
                continue
            patch = conf_t[y1:y2, x1:x2].reshape(-1)
            k = max(1, int(0.1 * patch.numel()))
            low_k = torch.topk(patch, k, largest=False).values
            out[t, n, 0] = patch.mean()
            out[t, n, 1] = patch.min()
            out[t, n, 2] = low_k.mean()
            out[t, n, 3] = patch.std() if patch.numel() > 1 else 0.0
    return out


def track_features_from_boxes(box_logits: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    """Compact per-frame geometric features for one clip's tracks.

    Args:
        box_logits: (T, N, 5) raw box_head output -- (cx, cy, w, h,
            objectness_logit) -- for N tracks over T frames. Raw/unbounded;
            sigmoid is applied here (box_head's output is deliberately
            unsquashed so the L1/GIoU box loss sees a smooth regression
            target, see query_head.py's box_head docstring).
        present: (T, N) bool -- whether each track is actually present in
            each frame. Supplied by the caller rather than derived here,
            because "present" means different things in different contexts:
            during TRAINING it comes from the GT box stack's
            ABSENT_BOX_SENTINEL frames, while at INFERENCE it comes from
            whether windowed track association actually observed the track
            in that frame (see utils/visualize.py's _run_windowed_inference).

    Returns:
        (T, N, TRACK_FEATURE_DIM) float.

    Absent frames are zeroed in every channel EXCEPT the presence flag, so
    an absent frame contributes a distinct, unambiguous all-zero-plus-flag
    pattern rather than whatever arbitrary box the model happened to emit
    for a frame where the object wasn't there. The presence flag is kept
    as an explicit INPUT (not used to mask attention) so the aggregator can
    learn from the presence PATTERN itself -- how long a track persists, and
    whether it disappears mid-clip, is exactly the kind of signal the
    pipeline's coverage/occlusion gates care about.
    """
    coords = box_logits[..., :4].sigmoid()  # (T, N, 4) in [0,1]
    cx, cy, w, h = coords.unbind(dim=-1)
    objectness = box_logits[..., 4].sigmoid()  # (T, N)

    area = (w * h).clamp(min=0.0, max=1.0)
    aspect_ratio = w / (h.abs() + 1e-6)

    features = torch.stack([objectness, cx, cy, w, h, area, aspect_ratio], dim=-1)  # (T, N, 7)

    present_f = present.to(features.dtype)
    features = features * present_f.unsqueeze(-1)
    return torch.cat([features, present_f.unsqueeze(-1)], dim=-1)  # (T, N, 8)


def presence_from_gt_boxes(gt_boxes: torch.Tensor) -> torch.Tensor:
    """gt_boxes: (N, T, 4) GT box stack with ABSENT_BOX_SENTINEL marking
    frames where the instance isn't present (see ytvis_dataloader.py).
    Returns (T, N) bool presence, transposed to the (T, N) convention
    track_features_from_boxes expects."""
    sentinel = torch.as_tensor(ABSENT_BOX_SENTINEL, dtype=gt_boxes.dtype, device=gt_boxes.device)
    present = (gt_boxes != sentinel).any(dim=-1)  # (N, T)
    return present.transpose(0, 1)  # (T, N)


class TrackClassHead(nn.Module):
    """Bidirectional temporal aggregator: (T, N, TRACK_FEATURE_DIM) -> (N,).

    One logit per TRACK for the whole clip (no time axis in the output) --
    see module docstring. Each track is aggregated independently; tracks do
    NOT attend to each other. That is deliberate: reconstructability is a
    property of an object and the camera's coverage of it, and letting
    tracks attend to each other would invite exactly the kind of
    scene-level shortcut (every object in this clip is hard, so predict
    hard for all of them) that the small effective sample size already
    makes tempting.
    """

    def __init__(
        self,
        feature_dim: int = TRACK_FEATURE_DIM,  # pass TRACK_FEATURE_DIM + APPEARANCE_DIM to use appearance
        hidden_dim: int = CONFIG.model.track_class_hidden_dim,
        num_layers: int = CONFIG.model.track_class_layers,
        num_heads: int = CONFIG.model.track_class_heads,
        max_frames: int = CONFIG.model.track_class_max_frames,
        dropout: float = CONFIG.model.track_class_dropout,
        feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames

        # CHANNEL (not element) dropout over the raw input features: a
        # dropped feature is zeroed for EVERY frame of a track for that
        # forward pass, so the head cannot recover it from neighbouring
        # timesteps the way per-element dropout would allow.
        #
        # This is aimed squarely at a specific failure mode. Three feature
        # sets -- 8 geometric, +8 appearance, +4 depth-conf -- all plateaued
        # at ~0.67-0.68 val AUROC. One explanation is that the head leans
        # almost entirely on a couple of geometric dims and never learns to
        # use the rest; channel dropout makes that strategy lossy and forces
        # redundant encodings. If val AUROC is UNCHANGED under heavy channel
        # dropout, the extra feature blocks were carrying no signal the head
        # was using, which is diagnostic in itself.
        self.feature_dropout = feature_dropout

        self.input_proj = nn.Linear(feature_dim, hidden_dim, bias=True)

        # Learned absolute temporal position embeddings, sized to the
        # LONGEST span this head will ever see. Training clips are short
        # (CONFIG.data.num_frames) while inference tracks can span a whole
        # video, so positions beyond what training exercised would be
        # untrained -- callers running on long tracks should SUBSAMPLE to
        # at most max_frames rather than relying on extrapolation here
        # (see interpolate_positions below for the resampling helper).
        self.pos_embed = nn.Parameter(torch.zeros(max_frames, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # A CLS-style learned summary token per track: attends over the
        # track's frames and carries the pooled verdict. Preferred over
        # mean-pooling because the decision is driven by a FEW informative
        # frames (the ones showing the back/side, or the ones where the
        # object is badly occluded) rather than by the average frame --
        # mean-pooling is exactly the fixed aggregation this module exists
        # to replace (see postprocess.py's classifier_scores).
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.classifier = nn.Linear(hidden_dim, 1, bias=True)

    def forward(self, track_features: torch.Tensor) -> torch.Tensor:
        """track_features: (T, N, TRACK_FEATURE_DIM) for N tracks over T
        frames (see track_features_from_boxes). Returns (N,) logits -- one
        per track for the whole clip.

        N == 0 (a clip with no GT tracks) returns an empty (0,) tensor
        rather than erroring; train.py's accumulation loop hits this for
        the ~10% of videos measured to have zero surviving GT tracks.
        """
        num_frames, num_tracks, _ = track_features.shape
        if num_tracks == 0:
            return track_features.new_zeros((0,))
        if num_frames > self.max_frames:
            raise ValueError(
                f"track_features has {num_frames} frames but this head was built for at most "
                f"{self.max_frames} (CONFIG.model.track_class_max_frames). Subsample the track "
                f"to at most max_frames frames before calling -- see this module's pos_embed "
                f"docstring for why extrapolating past trained positions is not supported."
            )

        if self.training and self.feature_dropout > 0.0:
            # One Bernoulli mask per (track, feature), BROADCAST over frames
            # -- shape (1, N, F), not (T, N, F). Scaled by 1/keep so the
            # expected input magnitude is unchanged at eval time.
            keep = 1.0 - self.feature_dropout
            mask = track_features.new_empty((1, num_tracks, track_features.shape[-1]))
            mask.bernoulli_(keep).div_(keep)
            track_features = track_features * mask

        # (T, N, F) -> (N, T, hidden): each track is its own sequence in the
        # batch dimension, so tracks never attend to one another.
        x = self.input_proj(track_features).transpose(0, 1)  # (N, T, hidden)
        x = x + self.pos_embed[:num_frames].unsqueeze(0)

        cls = self.cls_token.expand(num_tracks, -1, -1)  # (N, 1, hidden)
        x = torch.cat([cls, x], dim=1)  # (N, 1 + T, hidden)

        encoded = self.encoder(x)
        summary = self.norm(encoded[:, 0])  # (N, hidden) -- the CLS slot
        return self.classifier(summary).squeeze(-1)  # (N,)


def subsample_frame_indices(num_frames: int, max_frames: int) -> list[int]:
    """Evenly-spaced indices covering [0, num_frames) in at most
    max_frames picks, preserving order and always including the first and
    last frame.

    Used to fit a long inference track (a whole video, potentially hundreds
    of frames) into the span TrackClassHead was trained on. Deliberately
    STRIDED-across-the-whole-track rather than a contiguous window: the
    pipeline's reconstructability gates are about coverage across the full
    camera trajectory (angular_span_deg, back_or_side_visible), so a
    contiguous chunk of a long orbit would systematically understate
    coverage in a way an evenly-spread sample does not.
    """
    if num_frames <= max_frames:
        return list(range(num_frames))
    step = (num_frames - 1) / (max_frames - 1)
    return [min(num_frames - 1, round(i * step)) for i in range(max_frames)]


class TrackCoverageHead(nn.Module):
    """CAUSAL per-frame cumulative-coverage regressor:
    (T, N, feature_dim) -> (N, T), monotone non-decreasing along T.

    Sibling of TrackClassHead, not a replacement. TrackClassHead answers
    the pipeline's end-of-clip verdict with a bidirectional aggregator and
    a CLS token; this head answers a DIFFERENT, denser question, and both
    read the same cached features.

    WHY CAUSAL HERE, WHEN TrackClassHead IS DELIBERATELY BIDIRECTIONAL
    -------------------------------------------------------------------
    This module's docstring argues for bidirectional aggregation, because
    "a frame late in the clip can inform the verdict about an early
    frame". That reasoning is correct FOR THAT TARGET: judge_accepted is
    one verdict about the whole clip, so every frame is legitimately
    evidence about it.

    It does not carry over to this target. The pipeline operator
    (2026-11-26) defined gt_surface_visibility_fraction as: sample points
    on the object's surface; a point counts as seen if it is visible in
    ANY frame; the label is the fraction seen at least once. So the
    per-frame series is

        y_t = |union of points seen in frames 0..t| / |all points|

    which is a function of frames 0..t ONLY. Letting position t attend to
    frame t+5 would let the model read off coverage it has not been shown
    yet -- not a modelling choice but a leak, and one that would inflate
    validation while being unavailable at deployment, where the question
    is "given what I have watched so far, is there more to gain from
    continuing". Hence the causal mask.

    WHY INCREMENTS, NOT VALUES
    -------------------------------------------------------------------
    y_t is monotone non-decreasing BY CONSTRUCTION (a union only grows).
    Predicting y_t directly would let the model emit a decreasing curve
    and need a penalty to discourage it -- a constraint it can violate.
    Instead the head emits a non-negative increment per frame and takes a
    cumulative sum, so monotonicity is STRUCTURAL: no penalty, no
    violable soft constraint, and the gradient of a late-frame loss
    reaches every earlier increment.

    WHY FRAME 0 IS UNCONSTRAINED
    -------------------------------------------------------------------
    y_0 is not a small increment from zero -- it is typically the single
    largest jump in the curve. Measured over 175 exact-status objects in
    80 train videos (temp/measure_per_frame_labels.py): the MEDIAN object
    reaches 50% of its final coverage at frame 0, which is what one view
    of a roughly convex object shows. Forcing that through the same
    softplus increment head as the later refinements wastes capacity
    learning one large step, so y_0 gets its own unconstrained linear
    output and softplus increments run from frame 1 on. Monotonicity is
    unaffected: y_0 is the base and every later term only adds.

    OUTPUT RANGE. cumsum has no upper bound, while y_t <= 1 by
    definition. No clamp is applied: a clamp is a dead gradient exactly
    where the model is most wrong, and the labels do not crowd the
    ceiling (train mean 0.455, std 0.162, max 0.997). predict_clipped()
    is provided for inference, where a >1 reading is simply wrong rather
    than informative. If training predictions routinely exceed 1, prefer
    reparameterising to y_t = 1 - prod(1 - sigma_i) over adding a clamp.
    """

    def __init__(
        self,
        feature_dim: int = TRACK_FEATURE_DIM,
        hidden_dim: int = CONFIG.model.track_class_hidden_dim,
        num_layers: int = CONFIG.model.track_class_layers,
        num_heads: int = CONFIG.model.track_class_heads,
        max_frames: int = CONFIG.model.track_class_max_frames,
        dropout: float = CONFIG.model.track_class_dropout,
        feature_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_frames = max_frames
        self.feature_dropout = feature_dropout

        self.input_proj = nn.Linear(feature_dim, hidden_dim, bias=True)
        self.pos_embed = nn.Parameter(torch.zeros(max_frames, hidden_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # NO cls_token. TrackClassHead prepends one at position 0 and reads
        # the pooled verdict out of it; here every position is an output,
        # and a prepended summary slot would shift the causal mask's
        # diagonal by one -- an off-by-one that leaks frame t into the
        # prediction for t-1 while still looking like a correct mask.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-6)

        # Two output paths: the frame-0 base and the per-frame increments.
        self.base = nn.Linear(hidden_dim, 1, bias=True)
        self.increment = nn.Linear(hidden_dim, 1, bias=True)
        # Start increments SMALL but not dead. The bias dominates at init
        # (softplus(-3) ~ 0.049 per frame) so an untrained head predicts a
        # gently rising curve rather than one that ramps to an absurd
        # value: with 64 frames, a default softplus(0) ~ 0.693 per frame
        # would start training at y_63 ~ 44.
        #
        # The WEIGHT must stay nonzero. Zeroing it (the first version
        # here) made increment() a pure function of its bias -- a constant
        # independent of the input -- so every increment was identically
        # 0.049, perturbing any frame's features changed nothing, and a
        # loss on the last position delivered gradient only to frame 0 via
        # the base path. Training would eventually move the weight off
        # zero, but the head would start with no ability to tell frames
        # apart, which is the opposite of the intent.
        nn.init.normal_(self.increment.weight, std=0.01)
        nn.init.constant_(self.increment.bias, -3.0)

    def forward(self, track_features: torch.Tensor) -> torch.Tensor:
        """track_features: (T, N, feature_dim). Returns (N, T) predicted
        cumulative coverage, monotone non-decreasing along dim 1.

        N == 0 returns an empty (0, T) tensor, matching TrackClassHead's
        handling of clips with no GT tracks.
        """
        num_frames, num_tracks, _ = track_features.shape
        if num_tracks == 0:
            return track_features.new_zeros((0, num_frames))
        if num_frames > self.max_frames:
            raise ValueError(
                f"track_features has {num_frames} frames but this head was built for at most "
                f"{self.max_frames} (CONFIG.model.track_class_max_frames). Subsample the track "
                f"to at most max_frames frames before calling."
            )

        if self.training and self.feature_dropout > 0.0:
            keep = 1.0 - self.feature_dropout
            mask = track_features.new_empty((1, num_tracks, track_features.shape[-1]))
            mask.bernoulli_(keep).div_(keep)
            track_features = track_features * mask

        x = self.input_proj(track_features).transpose(0, 1)  # (N, T, hidden)
        x = x + self.pos_embed[:num_frames].unsqueeze(0)

        # Strictly upper-triangular -True- mask: position i may attend to
        # j <= i. diagonal=1 keeps the diagonal False so a position can
        # always see ITSELF -- diagonal=0 would mask the diagonal too and
        # row 0 would have nothing to attend to, giving NaN after softmax.
        causal = torch.triu(
            torch.ones(num_frames, num_frames, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        encoded = self.norm(self.encoder(x, mask=causal))  # (N, T, hidden)

        base = self.base(encoded[:, 0]).squeeze(-1)                 # (N,)
        inc = nn.functional.softplus(self.increment(encoded).squeeze(-1))  # (N, T)
        # inc[:, 0] is discarded: frame 0 is the unconstrained base, and
        # adding an increment there would double-count it.
        steps = torch.cat([base.unsqueeze(1), inc[:, 1:]], dim=1)   # (N, T)
        return torch.cumsum(steps, dim=1)

    @torch.no_grad()
    def predict_clipped(self, track_features: torch.Tensor) -> torch.Tensor:
        """forward() clamped to [0, 1] for inference. Not used in training:
        a clamp there is a dead gradient exactly where the model is most
        wrong (see the class docstring on output range)."""
        return self.forward(track_features).clamp_(0.0, 1.0)

