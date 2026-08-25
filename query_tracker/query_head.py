"""
VidEoMT-style query-propagation/tracking head, operating on VGGT-Omega
aggregator patch tokens instead of DINOv2/DINOv3 patch tokens.

Module tree (names/shapes) matches the released VidEoMT checkpoint so its
weights can be warm-started via `load_state_dict(..., strict=False)`
(`strict=False` because `projection` has no VidEoMT counterpart -- it only
exists to adapt VGGT-Omega's 2048-dim cached features down to VidEoMT's
1024-dim query space, and `class_head` -- see below -- is a different shape
than VidEoMT's own, so it also loads only by best-effort key match, see
load_query_head_warmstart in query_tracker.py).

See vggt_omega/utils patch_tokens.py for how patch tokens are produced, and
the VidEoMT integration notes in memory for the full design rationale
(query fusion formula, first-appearance Hungarian matching, why L1 blocks
are not ported, etc).

CLASS_HEAD, TAKE TWO -- CONDITIONED ON MASK STATS, NOT FREE-FLOATING
-----------------------------------------------------------------------
An earlier version of this model had NO classifier at all: a 2-class
softmax class_head was tried first and reproducibly collapsed to predicting
no-object for every query regardless of input (eos_coef sweeps, LogitNorm,
focal loss, dedicated weight_decay all tried and failed -- see criterion.py's
"NO CLASSIFICATION LOSS" section for the full history), so it was removed
entirely and keep/discard was derived purely from mask_confidence_scores
(postprocess.py) instead. That sidestepped the collapse but created a NEW,
structurally different problem: mask_confidence_scores has no notion of
object identity, only "is this query's own thresholded region internally
consistent" -- so the model learned to produce confident, sharp, wrong blobs
freely (confirmed via debug_eval.py on a real 55k-iteration checkpoint: 100+
kept false-positive detections per video, including on a video with 0 GT
tracks). Mask-only supervision turned out to be structurally WORSE than a
real classifier at learning "produce nothing" -- VidEoMT's own criterion
(criterion_videomt.py) has no empty-mask loss at all and doesn't need one,
because its classifier (loss_ce, eos_coef-weighted) independently gates
keep/discard, decoupled from mask shape entirely.

This class_head is scoped differently from the original to avoid repeating
that first collapse: instead of `class_logit = Linear(query_embedding)` (a
fully independent prediction, free to collapse to a constant no-object
output regardless of input, which is exactly what happened), it's
`class_logit = MLP(concat(query_embedding, mask_confidence_score,
fg_pixel_fraction, max_prob))` -- see `_mask_stats_for_classifier` and
`predict_class_logits`. Conditioning on mask-derived stats means the
classifier CANNOT collapse to a constant without contradicting signals from
the mask branch, which trains reliably (matched-query IoU 0.75-0.95
throughout every prior run) -- a real object's mask stats (high confidence,
sensible area, high max_prob) and a hallucinated blob's mask stats both flow
through the SAME few input features, so the classifier's job is now the
much easier one of learning a decision boundary in that small, well-behaved
feature space, rather than an independent ~150:1-imbalanced classification
problem with no informative input signal to lean on.

DEPTH-FUSED MASK PREDICTION (use_dense_head_for_masks)
-----------------------------------------------------------------------
Optional, off by default. When enabled (QueryTracker constructed with
use_dense_head_for_masks=True), VGGT-Omega's frozen DenseHead's per-frame
depth + depth_confidence predictions are fused into upscaled_features (the
shared, learned full-resolution feature map every query's mask logits are
dot-producted against, see forward_frame) via a single 1x1 conv
(self.depth_fusion) that projects [upscaled_features; depth;
depth_confidence] back down to query_dim channels -- so every mask
prediction (final AND every aux/deep-supervision layer, since they all
share one upscaled_features per frame) sees the SAME depth signal, with no
change to mask_head/predict_mask_logits/the patch-grid-resolution masked-
attention gating path (those stay depth-free; only the final full-
resolution mask logits are affected).

Motivation: real object boundaries frequently coincide with depth
discontinuities, and a real, live training run's diagnostic evidence (see
memory: an SA-V-pretrained-then-Nymeria-finetuned checkpoint, both with a
frozen and a fully unfrozen mask branch, and both with an independently
class_head reset from scratch) showed a persistent, unmoving AP-vs-IoU gap
(AP ~0.02 despite matched-query IoU ~0.20-0.23) driven by a high rate of
confident false-positive detections with no real GT object underneath
(e.g. a large, diffuse, texture-following blob spanning floor+wall+couch
with no coherent object-shaped boundary) -- exactly the kind of spurious
region a real depth discontinuity would NOT support (a genuine object
occupies one depth plane; a blob spanning floor and wall spans very
different depths), so giving the mask branch direct access to depth is a
plausible, targeted fix for that specific failure mode, distinct from
(and complementary to) dataset/domain-match fixes.

self.depth_fusion's bias is zero-initialized (weight is NOT -- a 1x1 conv
still needs nonzero weights to be trainable/useful from step 0) so early
training starts close to (not exactly) the pre-fusion behavior rather than
an arbitrary random mixing of channels neither mask_head nor upscale were
ever trained against.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from query_tracker.config import CONFIG
from query_tracker.layers import block_forward_with_attn_mask, build_l2_blocks, build_upscale


def mask_stats_for_classifier(mask_logits: torch.Tensor, mask_threshold: float = CONFIG.eval.mask_threshold) -> torch.Tensor:
    """mask_logits: (..., num_queries, H, W) (any number of leading batch/
    time dims). Returns (..., num_queries, 3): per-query
    [mask_confidence_score, fg_pixel_fraction, max_prob], the classifier's
    mask-derived input features (see module docstring, "CLASS_HEAD, TAKE
    TWO"). All three are computed directly from mask_logits with no learned
    parameters, so they carry the SAME signal mask_confidence_scores
    (postprocess.py) computes at eval time -- the classifier sees exactly
    what a mask-confidence-only scorer would have seen, plus the query
    embedding for additional context.

    - mask_confidence_score: mean sigmoid probability over the query's own
      thresholded (> mask_threshold) foreground pixels, 0.0 if none (same
      definition as postprocess.mask_confidence_scores, reimplemented here
      to avoid a circular import between query_head.py and postprocess.py).
    - fg_pixel_fraction: thresholded foreground pixel count / total pixels
      -- resolution-independent, so this feature means the same thing
      whether mask_logits is a small aux-layer grid or the final full-res
      output.
    - max_prob: max sigmoid probability anywhere in the mask -- distinguishes
      "no confident prediction at all" (low max_prob) from "confident but
      diffuse" (low mask_confidence_score, high max_prob would be
      contradictory and shouldn't happen, but max_prob alone catches queries
      whose peak confidence is already low, before even applying
      mask_threshold).
    """
    probs = mask_logits.sigmoid()
    is_foreground = probs > mask_threshold
    total_pixels = mask_logits.shape[-2] * mask_logits.shape[-1]

    fg_prob_sum = (probs * is_foreground).sum(dim=(-2, -1))
    fg_pixel_count = is_foreground.sum(dim=(-2, -1)).float()
    mask_confidence_score = torch.where(
        fg_pixel_count > 0, fg_prob_sum / fg_pixel_count.clamp(min=1), torch.zeros_like(fg_prob_sum)
    )
    fg_pixel_fraction = fg_pixel_count / total_pixels
    max_prob = probs.amax(dim=(-2, -1))

    return torch.stack([mask_confidence_score, fg_pixel_fraction, max_prob], dim=-1)


class StatsConditionedClassHead(nn.Module):
    """Two-branch classifier that keeps mask stats numerically relevant.

    Query embedding (1024-d) and mask stats (3-d) are projected in separate
    branches before fusion, preventing the tiny 3-d stats signal from being
    drowned out by the high-dimensional query stream at initialization.

    mask_stats is NOT normalized before stats_proj -- an nn.LayerNorm(3)
    was tried first and was actively harmful: LayerNorm normalizes ACROSS
    the last dim, i.e. across each query's OWN 3 stats relative to each
    OTHER, which subtracts out exactly the absolute-magnitude signal that
    matters here (a genuinely-empty query's stats are UNIFORMLY low, e.g.
    [0.03, 0.01, 0.05]; a real detection's are UNIFORMLY high, e.g.
    [0.85, 0.3, 0.9] -- LayerNorm z-scores each triplet against its own
    mean/variance, so both cases can end up looking similarly "normalized"
    despite wildly different absolute confidence). Confirmed via a real
    training run: unmatched queries' mask_confidence was correctly low
    (mean 0.03-0.08) while their classifier_score stayed high (mean
    0.81-0.90) even after adding this two-branch architecture specifically
    to fix numeric-scale drowning -- the LayerNorm was destroying the very
    signal the branch separation was meant to preserve. mask_stats is
    already bounded in [0,1] by construction (sigmoid outputs / pixel
    fractions), so no normalization is needed before stats_proj.
    """

    def __init__(self, query_dim: int, hidden_dim: int, stats_dim: int = 3, stats_hidden_dim: int = 64) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim, eps=1e-6)
        self.query_proj = nn.Linear(query_dim, hidden_dim, bias=True)

        self.stats_proj = nn.Linear(stats_dim, stats_hidden_dim, bias=True)

        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + stats_hidden_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, 1, bias=True),
        )

    def forward(self, queries: torch.Tensor, mask_stats: torch.Tensor) -> torch.Tensor:
        query_features = F.gelu(self.query_proj(self.query_norm(queries)))
        stats_features = F.gelu(self.stats_proj(mask_stats))
        fused = torch.cat([query_features, stats_features], dim=-1)
        return self.fuse(fused).squeeze(-1)


class QueryHead(nn.Module):
    def __init__(
        self,
        vggt_dim: int = 2 * CONFIG.model.embed_dim,
        query_dim: int = CONFIG.model.query_dim,
        num_queries: int = CONFIG.model.num_queries,
        l2_depth: int = CONFIG.model.l2_depth,
        num_heads: int = CONFIG.model.query_num_heads,
        num_upscale_stages: int = 2,
        use_dense_head_for_masks: bool = False,
    ) -> None:
        super().__init__()

        self.query_dim = query_dim
        self.num_queries = num_queries
        self.use_dense_head_for_masks = use_dense_head_for_masks

        # Adapts VGGT-Omega's 2x-embed-dim cached patch tokens (frame-block +
        # inter-frame-block concat) down to VidEoMT's query embedding dim.
        # No VidEoMT counterpart -- excluded from warm-start loading.
        self.projection = nn.Sequential(
            nn.Linear(vggt_dim, query_dim, bias=True),
            nn.LayerNorm(query_dim, eps=1e-5),
        )

        self.q = nn.Embedding(num_queries, query_dim)
        self.query_updater = nn.Linear(query_dim, query_dim, bias=True)

        self.blocks = build_l2_blocks(dim=query_dim, num_heads=num_heads, depth=l2_depth)

        # Normalizes each block's query output before it's used for mask
        # prediction AND before it re-enters fuse_queries next frame.
        # Matches VidEoMT's checkpoint key exactly ("norm.weight"/
        # "norm.bias") -- previously treated as an inert trailing backbone
        # norm with no counterpart here and skipped on warm-start (see
        # load_query_head_warmstart in query_tracker.py), which was wrong:
        # timm's Block is pre-LN (LayerNorm only on each sub-layer's INPUT,
        # never on the residual stream itself), so with no norm anywhere on
        # the query stream, `query_updater(output_queries) + Q^lrn` in
        # fuse_queries compounds output_queries' scale multiplicatively every
        # frame with nothing to pull it back down -- confirmed via a live
        # 4-GPU run where output_queries' norm grew ~30x (553 -> 16172) over
        # 9460 iterations. See the class-collapse investigation in memory.
        self.norm = nn.LayerNorm(query_dim, eps=1e-6)

        self.mask_head = nn.Sequential(
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, query_dim, bias=True),
        )
        self.upscale = build_upscale(dim=query_dim, num_stages=num_upscale_stages)

        # See module docstring, "DEPTH-FUSED MASK PREDICTION". Projects
        # [upscaled_features; depth; depth_confidence] (query_dim + 2
        # channels, concatenated) back down to query_dim channels, so
        # _mask_logits_from_queries's einsum against mask_embed (query_dim)
        # is unaffected by fusion -- only constructed when actually needed
        # (use_dense_head_for_masks=True), so a run that doesn't use depth
        # fusion carries zero extra parameters/compute over the original
        # mask_head/upscale-only path.
        self.depth_fusion: nn.Conv2d | None = None
        if use_dense_head_for_masks:
            self.depth_fusion = nn.Conv2d(query_dim + 2, query_dim, kernel_size=1, bias=True)
            nn.init.zeros_(self.depth_fusion.bias)

        # See module docstring, "CLASS_HEAD, TAKE TWO". Separate normalized
        # query/stats branches ensure the 3 mask-derived stats remain
        # load-bearing rather than being numerically drowned out by the
        # 1024-d query embedding at initialization.
        self.class_head = StatsConditionedClassHead(
            query_dim=query_dim,
            hidden_dim=CONFIG.model.classifier_hidden_dim,
        )

    def fuse_queries(self, prev_output_queries: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        """Q_t^F = Linear(Q_{t-1}^S) + Q^lrn. At t=0 (prev_output_queries is
        None) this reduces to just Q^lrn, per the design doc."""
        learned_queries = self.q.weight.unsqueeze(0).expand(batch_size, -1, -1)
        if prev_output_queries is None:
            return learned_queries
        return self.query_updater(prev_output_queries) + learned_queries

    def predict_mask_logits(self, queries: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """queries: (B, num_queries, query_dim). patch_tokens: (B, N, query_dim)
        (patch-grid resolution, NOT upscaled). Returns (B, num_queries, N)
        mask logits at patch-grid resolution -- used both for masked
        attention (see run_l2_blocks) and, at the final block, as the input
        to upscale_patch_tokens for the returned full-res mask_logits."""
        mask_embed = self.mask_head(queries)  # (B, num_queries, query_dim)
        return torch.einsum("bqd,bnd->bqn", mask_embed, patch_tokens)

    def run_l2_blocks(
        self,
        fused_queries: torch.Tensor,
        patch_tokens: torch.Tensor,
        attn_mask_probs: list[torch.Tensor] | None = None,
    ) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        """Joint self-attention over [queries; patch_tokens] at each of
        `self.blocks`, with EoMT-style masked attention: before block i runs,
        an intermediate mask is predicted from the queries currently entering
        that block (same mask_head/patch-dot-product mechanism as the final
        mask output, but at patch-grid resolution -- no upscale needed just
        to gate attention). Each query is independently restricted to attend
        only to patches inside its own predicted mask with probability
        `attn_mask_probs[i]` (0.0 = never masked, i.e. plain self-attention,
        1.0 = always masked); unmasked queries and all patch<->patch/query
        attention are completely unaffected. A query whose predicted mask is
        empty falls back to full (unmasked) attention for that query, since
        gating it to zero patches would produce an all -inf attention row and
        NaN after softmax (see the mask-annealing design notes in memory).

        `attn_mask_probs=None` (default) skips masking entirely (identical to
        the pre-annealing behavior: plain `block(x)` calls, no intermediate
        mask prediction) -- e.g. for eval/inference once annealing has fully
        decayed to 0.0 everywhere, this avoids the wasted mask-head calls.

        Mask prediction is anchored to each block's OWN output (not its
        input): block i's output queries predict the mask that (a) gates
        block i+1's query-to-patch attention and (b) is block i's auxiliary
        deep-supervision target. Block 0's attention is gated by a mask
        predicted from the queries entering block 0 (`fused_queries`, pre-L2
        refinement) since no block output exists yet at that point.

        Returns dict with "output_queries" (B, num_queries, query_dim, final
        block's query output), "block_query_outputs" (list of (B,
        num_queries, query_dim), one per block INCLUDING the final one -- for
        mask deep supervision), and "aux_mask_logits" (list of (B,
        num_queries, N) patch-grid-resolution mask logits, one per block
        INCLUDING the final block, i.e. len == len(self.blocks) -- the caller
        uses the last entry as the final mask output's basis, and all entries
        for deep supervision).
        """
        num_queries = fused_queries.shape[1]
        queries = fused_queries
        gating_mask_logits = self.predict_mask_logits(queries, patch_tokens)

        block_query_outputs = []
        aux_mask_logits = []
        for i, block in enumerate(self.blocks):
            attn_mask = None
            prob = attn_mask_probs[i] if attn_mask_probs is not None else None
            if prob is not None and float(prob) > 0.0:
                attn_mask = self._build_attn_mask(gating_mask_logits, patch_tokens.shape[1], prob)

            x = torch.cat([queries, patch_tokens], dim=1)
            x = block_forward_with_attn_mask(block, x, attn_mask)
            # Normalize the query slice of each block's output -- timm's
            # Block is pre-LN (LayerNorm only on each sub-layer's INPUT, see
            # layers.py/block_forward_with_attn_mask), so the residual stream
            # itself is otherwise never rescaled. Since these queries get fed
            # straight into fuse_queries next FRAME via query_updater (a bare
            # Linear with no norm of its own), an unnormalized stream
            # compounds in scale every block AND every frame with nothing to
            # pull it back down -- see self.norm's docstring in __init__ for
            # the full mechanism and the live-run evidence that motivated
            # this fix.
            queries = self.norm(x[:, :num_queries])

            block_query_outputs.append(queries)
            gating_mask_logits = self.predict_mask_logits(queries, patch_tokens)
            aux_mask_logits.append(gating_mask_logits)

        return {
            "output_queries": queries,
            "block_query_outputs": block_query_outputs,
            "aux_mask_logits": aux_mask_logits,
        }

    @staticmethod
    def _build_attn_mask(mask_logits: torch.Tensor, num_patches: int, prob: torch.Tensor) -> torch.Tensor:
        """mask_logits: (B, num_queries, N). Returns an additive attention
        mask (B, 1, num_queries + N, num_queries + N) for SDPA, with 0.0
        where attention is allowed and -inf where it's blocked. Only the
        query-to-patch sub-block (rows [0:num_queries], cols
        [num_queries:num_queries+N]) is ever restricted -- query-to-query,
        patch-to-patch, and patch-to-query stay fully open (see class
        docstring / mask-annealing design notes)."""
        batch_size, num_queries = mask_logits.shape[:2]
        total = num_queries + num_patches
        device, dtype = mask_logits.device, mask_logits.dtype

        predicted_fg = mask_logits.sigmoid() > 0.5  # (B, num_queries, N)
        query_is_masked = torch.rand(batch_size, num_queries, device=device) < prob  # (B, num_queries)
        # Empty-mask fallback: a query with no foreground patches predicted
        # falls back to unmasked (full) attention -- masking it would zero
        # out its entire query-to-patch attention row, producing all -inf
        # logits and NaN after softmax.
        has_foreground = predicted_fg.any(dim=-1)  # (B, num_queries)
        apply_mask = query_is_masked & has_foreground  # (B, num_queries)

        block_bias = torch.zeros(batch_size, num_queries, num_patches, device=device, dtype=dtype)
        block_bias = torch.where(predicted_fg, block_bias, torch.finfo(dtype).min)
        block_bias = torch.where(apply_mask.unsqueeze(-1), block_bias, torch.zeros_like(block_bias))

        attn_mask = torch.zeros(batch_size, total, total, device=device, dtype=dtype)
        attn_mask[:, :num_queries, num_queries:] = block_bias
        return attn_mask.unsqueeze(1)  # (B, 1, total, total) -- broadcasts over heads

    def upscale_patch_tokens(self, patch_tokens: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
        """(B, N, D) patch tokens -> (B, D, H_up, W_up) upsampled feature map."""
        batch_size, num_patches, dim = patch_tokens.shape
        if num_patches != patch_h * patch_w:
            raise ValueError(
                f"patch_tokens has {num_patches} tokens but patch_h*patch_w = {patch_h * patch_w}"
            )
        x = patch_tokens.transpose(1, 2).reshape(batch_size, dim, patch_h, patch_w)
        return self.upscale(x)

    def forward_frame(
        self,
        patch_tokens: torch.Tensor,
        patch_h: int,
        patch_w: int,
        prev_output_queries: torch.Tensor | None,
        attn_mask_probs: list[torch.Tensor] | None = None,
        depth: torch.Tensor | None = None,
        depth_confidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run one frame's worth of query propagation.

        Args:
            patch_tokens: (B, N, vggt_dim) this frame's patch tokens (already
                projected down to `query_dim` if `vggt_dim == query_dim`,
                otherwise projected internally -- see `forward`).
            patch_h, patch_w: patch grid dims for this frame (N == patch_h * patch_w).
            prev_output_queries: (B, num_queries, query_dim) output queries
                from the previous frame, or None for the first frame.
            attn_mask_probs: optional per-block P_mask for masked attention
                (see run_l2_blocks); None disables masking entirely.
            depth: (B, H_d, W_d, 1) this frame's DenseHead depth prediction,
                or None. Only used if self.use_dense_head_for_masks (see
                module docstring, "DEPTH-FUSED MASK PREDICTION"); required
                (not None) in that case, ignored otherwise.
            depth_confidence: (B, H_d, W_d) this frame's DenseHead confidence
                prediction, paired with depth (same conditions apply).

        Returns:
            dict with "mask_logits" (B, num_queries, H_up, W_up),
            "class_logits" (B, num_queries) -- see predict_class_logits,
            "output_queries" (B, num_queries, query_dim) to feed into the
            next frame, and "aux_outputs" (list of dicts, one per L2 block
            INCLUDING the final one, each with that block's own "mask_logits"
            AND "class_logits" at the SAME resolution/shape as the
            top-level outputs -- for mask-annealing's required deep
            supervision; see the mask-annealing design notes in memory).
        """
        batch_size = patch_tokens.shape[0]
        fused_queries = self.fuse_queries(prev_output_queries, batch_size)

        l2_out = self.run_l2_blocks(fused_queries, patch_tokens, attn_mask_probs=attn_mask_probs)
        output_queries = l2_out["output_queries"]
        block_query_outputs = l2_out["block_query_outputs"]  # list of (B, num_queries, query_dim)

        # upscaled_features is the SAME learned (self.upscale conv stack)
        # full-resolution feature map used for every block's mask logits --
        # only mask_embed (from that block's own queries) varies per block.
        # This keeps self.upscale's conv weights on the gradient path from
        # every mask loss (final AND aux), unlike naively upsampling
        # patch-grid-resolution logits post-hoc, which would leave
        # self.upscale receiving no gradient at all.
        upscaled_features = self.upscale_patch_tokens(patch_tokens, patch_h, patch_w)  # (B, D, H_up, W_up)
        if self.use_dense_head_for_masks:
            upscaled_features = self._fuse_depth(upscaled_features, depth, depth_confidence)

        mask_logits = self._mask_logits_from_queries(output_queries, upscaled_features)
        class_logits = self.predict_class_logits(output_queries, mask_logits)

        # Each block's OWN query output (not the final block's) supervises
        # its own aux mask AND class prediction -- see run_l2_blocks' docstring.
        aux_outputs = []
        if attn_mask_probs is not None:
            for block_queries in block_query_outputs[:-1]:
                block_mask_logits = self._mask_logits_from_queries(block_queries, upscaled_features)
                aux_outputs.append({
                    "mask_logits": block_mask_logits,
                    "class_logits": self.predict_class_logits(block_queries, block_mask_logits),
                })

        return {
            "mask_logits": mask_logits,
            "class_logits": class_logits,
            "output_queries": output_queries,
            "aux_outputs": aux_outputs,
        }

    def _fuse_depth(
        self, upscaled_features: torch.Tensor, depth: torch.Tensor, depth_confidence: torch.Tensor,
    ) -> torch.Tensor:
        """upscaled_features: (B, D, H_up, W_up). depth: (B, H_d, W_d, 1).
        depth_confidence: (B, H_d, W_d). Returns (B, D, H_up, W_up) -- same
        shape as upscaled_features, with depth/confidence resized to
        (H_up, W_up) (DenseHead's own resolution generally differs from
        upscale's 4x-of-patch-grid resolution, see module docstring) and
        concatenated on the channel dim, then projected back down to D
        channels by self.depth_fusion (a 1x1 conv, so this is a per-pixel
        learned reweighting of [upscaled_features; depth; depth_confidence]
        -> D channels, not a spatial operation). depth is log-scale in
        DenseHead's own output convention (torch.exp'd already, so values
        are positive but can span a wide range) -- log1p here keeps the
        fused input on a more learnable scale, matching common depth-
        network practice, rather than feeding raw exp-scale depth directly
        into a freshly-initialized conv."""
        if depth is None or depth_confidence is None:
            raise ValueError("use_dense_head_for_masks=True requires depth and depth_confidence, got None")
        target_h, target_w = upscaled_features.shape[-2:]
        depth_hw = depth.squeeze(-1).unsqueeze(1)  # (B, 1, H_d, W_d)
        depth_conf_hw = depth_confidence.unsqueeze(1)  # (B, 1, H_d, W_d)
        depth_hw = torch.log1p(depth_hw)
        if depth_hw.shape[-2:] != (target_h, target_w):
            depth_hw = F.interpolate(depth_hw, size=(target_h, target_w), mode="bilinear", align_corners=False)
            depth_conf_hw = F.interpolate(depth_conf_hw, size=(target_h, target_w), mode="bilinear", align_corners=False)
        fused = torch.cat([upscaled_features, depth_hw.to(upscaled_features), depth_conf_hw.to(upscaled_features)], dim=1)
        return self.depth_fusion(fused)

    def _mask_logits_from_queries(self, queries: torch.Tensor, upscaled_features: torch.Tensor) -> torch.Tensor:
        """queries: (B, num_queries, query_dim). upscaled_features: (B, D,
        H_up, W_up). Returns (B, num_queries, H_up, W_up) full-resolution
        mask logits -- same mask_head + dot-product mechanism as the
        original (pre-annealing) single-call version, just callable per
        block now."""
        mask_embed = self.mask_head(queries)  # (B, num_queries, query_dim)
        return torch.einsum("bqd,bdhw->bqhw", mask_embed, upscaled_features)

    def predict_class_logits(self, queries: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        """queries: (B, num_queries, query_dim). mask_logits: (B, num_queries,
        H, W) -- the SAME mask logits this classifier's stats are computed
        from (final full-res output or an aux layer's own, see
        forward_frame). Returns (B, num_queries) class logits (single value
        per query -- binary real-object-vs-no-object, see module docstring
        "CLASS_HEAD, TAKE TWO" and __init__'s self.class_head)."""
        mask_stats = mask_stats_for_classifier(mask_logits).to(queries)  # (B, num_queries, 3)
        return self.class_head(queries, mask_stats)  # (B, num_queries)

    def forward(
        self,
        patch_tokens: torch.Tensor,
        patch_h: int,
        patch_w: int,
        attn_mask_probs: list[torch.Tensor] | None = None,
        initial_output_queries: torch.Tensor | None = None,
        depth: torch.Tensor | None = None,
        depth_confidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run query propagation over a full clip.

        Args:
            patch_tokens: (B, T, N, vggt_dim) patch tokens for every frame in
                the clip (T is the temporal/frame axis).
            patch_h, patch_w: patch grid dims (same for every frame in the clip).
            attn_mask_probs: optional per-block P_mask for masked attention,
                forwarded unchanged to every frame (see run_l2_blocks/
                forward_frame). None disables masking.
            depth: (B, T, H_d, W_d, 1) or None -- DenseHead's per-frame depth
                prediction, see module docstring "DEPTH-FUSED MASK
                PREDICTION". Required (not None) if self.use_dense_head_for_
                masks, ignored otherwise.
            depth_confidence: (B, T, H_d, W_d) or None, paired with depth
                (same conditions apply).
            initial_output_queries: (B, num_queries, query_dim) or None
                (default). Seeds fuse_queries' prev_output_queries for this
                clip's FIRST frame instead of the usual None (see
                fuse_queries -- None means "no prior state, use Q^lrn
                alone"). This is what lets a caller chain multiple forward()
                calls into effectively one longer clip WITHOUT running one
                giant recurrent unroll: pass the PREVIOUS call's returned
                "output_queries" (see Returns below) as this call's
                initial_output_queries, and query state threads across the
                call boundary exactly as it would have threaded across a
                frame boundary within a single call. Training never passes
                this (every training clip is self-contained, always None,
                see train.py) -- it exists for WINDOWED INFERENCE on videos
                longer than training ever used (see query_tracker/
                visualize.py's module docstring for why: VidEoMT's own demo
                does the same thing -- fixed-size inference windows chained
                via a `keep` flag carrying state across window boundaries --
                rather than a single unbounded-length forward pass, which
                would run the recurrence far outside its trained regime).

        Returns:
            dict with "mask_logits" (B, T, num_queries, H_up, W_up) and
            "class_logits" (B, T, num_queries), both stacked over frames in
            temporal order, "output_queries" (B, num_queries, query_dim) --
            this clip's FINAL frame's output_queries, for a caller to pass
            as the NEXT call's initial_output_queries (windowed inference;
            see that arg's docstring above) -- and "aux_outputs" (list of
            dicts, one per L2 block excluding the final one, each with
            "mask_logits"/"class_logits" of the SAME (B, T, ...) shapes as
            the top-level outputs -- for mask-annealing's deep supervision).
        """
        batch_size, num_frames, _, _ = patch_tokens.shape
        projected = self.projection(patch_tokens)  # (B, T, N, query_dim)

        mask_logits_per_frame = []
        class_logits_per_frame = []
        aux_mask_logits_per_frame = None
        aux_class_logits_per_frame = None
        prev_output_queries = initial_output_queries
        for t in range(num_frames):
            frame_out = self.forward_frame(
                projected[:, t], patch_h, patch_w, prev_output_queries, attn_mask_probs=attn_mask_probs,
                depth=depth[:, t] if depth is not None else None,
                depth_confidence=depth_confidence[:, t] if depth_confidence is not None else None,
            )
            mask_logits_per_frame.append(frame_out["mask_logits"])
            class_logits_per_frame.append(frame_out["class_logits"])
            prev_output_queries = frame_out["output_queries"]

            if frame_out["aux_outputs"]:
                if aux_mask_logits_per_frame is None:
                    num_aux = len(frame_out["aux_outputs"])
                    aux_mask_logits_per_frame = [[] for _ in range(num_aux)]
                    aux_class_logits_per_frame = [[] for _ in range(num_aux)]
                for i, aux in enumerate(frame_out["aux_outputs"]):
                    aux_mask_logits_per_frame[i].append(aux["mask_logits"])
                    aux_class_logits_per_frame[i].append(aux["class_logits"])

        aux_outputs = []
        if aux_mask_logits_per_frame is not None:
            for mask_logits_list, class_logits_list in zip(aux_mask_logits_per_frame, aux_class_logits_per_frame):
                aux_outputs.append({
                    "mask_logits": torch.stack(mask_logits_list, dim=1),
                    "class_logits": torch.stack(class_logits_list, dim=1),
                })

        return {
            "mask_logits": torch.stack(mask_logits_per_frame, dim=1),
            "class_logits": torch.stack(class_logits_per_frame, dim=1),
            "output_queries": prev_output_queries,
            "aux_outputs": aux_outputs,
        }

