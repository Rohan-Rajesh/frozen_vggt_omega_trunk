"""
VidEoMT-style query-propagation/tracking head, operating on VGGT-Omega
aggregator patch tokens instead of DINOv2/DINOv3 patch tokens.

Predicts a BOUNDING BOX (not a pixel-wise mask) per query -- see "BOX
REGRESSION, NOT MASK PREDICTION" below for why. `blocks`/`norm` still match
the released VidEoMT checkpoint's shapes so those two submodules warm-start
via `load_state_dict(..., strict=False)`; `projection` (adapts VGGT-Omega's
2048-dim cached features down to VidEoMT's 1024-dim query space) and
`box_head`/`class_head` have no VidEoMT counterpart and always train from
random init, loaded only by best-effort key match (see
load_query_head_warmstart in query_tracker.py).

See vggt_omega/utils patch_tokens.py for how patch tokens are produced, and
the VidEoMT integration notes in memory for the full design rationale
(query fusion formula, first-appearance Hungarian matching, why L1 blocks
are not ported, etc).

BOX REGRESSION, NOT MASK PREDICTION
-----------------------------------------------------------------------
This model previously predicted per-pixel masks (mask_head + upscale +
patch-token dot-product, EoMT-style masked attention with a mask-annealing
curriculum, an optional DenseHead depth-fusion input). Converted to
per-query bounding-box regression instead, because: (1) the real training
data (a custom pipeline selecting "reconstructable" objects) only labels a
SUBSET of visually-salient objects, and per-pixel losses (BCE/dice) punish
every pixel of an unlabeled-but-real object the model segments as wrong,
much more harshly than a box-level L1/GIoU loss punishes an imprecise
edge; (2) the downstream consumer (MV-SAM3D) only needs a cropped region
per object, for which a box suffices; (3) a box has no "diffuse blob" or
"checkerboard-textured false positive" failure mode the way a mask does --
these were the dominant, persistent failure patterns across many mask-based
training attempts (see criterion.py's and this file's git history / prior
docstring content for the full mask-era investigation, preserved there for
anyone reading blame). box_head is a small per-query MLP producing (cx, cy,
w, h, objectness_logit) directly from the query embedding -- no spatial
feature map, no upscale stage, no patch-token dot-product. Box coordinates
are normalized to [0,1] (image-relative), matching how ytvis_dataloader.py
stores derived ground-truth boxes.

EoMT-style masked attention (query-to-patch attention gated by intermediate
per-block mask predictions, with a mask-annealing curriculum) is dropped
entirely along with it -- box regression doesn't need iterative spatial-
attention refinement the way dense per-pixel prediction did. run_l2_blocks
is now plain self-attention over [queries; patch_tokens], no aux_outputs,
no deep supervision (aux/deep-supervision existed specifically to support
the annealing curriculum's need for intermediate blocks to have their own
loss signal; with masked attention gone there's no structural reason to
keep it -- only the FINAL L2 block's query output feeds box_head).

CLASS_HEAD -- CONDITIONED ON BOX STATS, NOT FREE-FLOATING
-----------------------------------------------------------------------
An earlier version of this model had NO classifier at all, and a still-
earlier free-floating classifier (`class_logit = Linear(query_embedding)`)
reproducibly collapsed to predicting no-object for every query regardless
of input under heavy class imbalance (eos_coef sweeps, LogitNorm, focal
loss, dedicated weight_decay all tried and failed -- see criterion.py's
"NO CLASSIFICATION LOSS" section for the full mask-era history). The fix
that worked was conditioning the classifier on stats derived from a
branch that trains reliably on its own (so the classifier can't collapse
to a constant without contradicting a signal it can't ignore) -- ported
here to box regression: `class_logit = MLP(concat(query_embedding,
box_stats))`, where box_stats includes objectness_logit.sigmoid() (a
learned confidence scalar, box_head's own 5th output, trained by the SAME
empty-query BCE pressure loss_class already provides) plus derived box
geometry (area, aspect ratio) -- see `box_stats_for_classifier` and
`predict_class_logits`. This is an UNVALIDATED port of a fix that was only
ever confirmed to work for mask-derived stats specifically (mask
confidence has a natural, sigmoid-bounded "how sure am I" reading a raw
box regression output doesn't share on its own) -- objectness_logit is
included precisely to give the classifier a comparably well-behaved
confidence signal to lean on instead of raw box coordinates alone. If
classifier collapse resurfaces under box regression, this conditioning
design is the first place to revisit.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from query_tracker.config import CONFIG
from query_tracker.layers import build_l2_blocks


def box_stats_for_classifier(box_logits: torch.Tensor) -> torch.Tensor:
    """box_logits: (..., num_queries, 5) -- (cx, cy, w, h, objectness_logit)
    per query, box_head's raw output (any number of leading batch/time
    dims). Returns (..., num_queries, 3): per-query [objectness,
    box_area, aspect_ratio], the classifier's box-derived input features
    (see module docstring, "CLASS_HEAD -- CONDITIONED ON BOX STATS").

    - objectness: box_head's own learned confidence scalar, sigmoid'd to
      [0,1] -- the primary signal, trained by the SAME empty-query BCE
      pressure loss_class already applies (see criterion.py's loss_labels),
      so it's a genuinely learned "how sure am I this is a real object"
      reading, not a derived geometry statistic. This is the box-regression
      analogue of mask_confidence_score in the mask-era design: a signal
      the box branch already trains reliably that the classifier can lean
      on without independently re-solving the same imbalanced problem.
    - box_area: w * h (both already in normalized [0,1] coordinates, so
      this is bounded [0,1] by construction, matching the mask-era
      fg_pixel_fraction's resolution-independent, pre-bounded convention).
    - aspect_ratio: w / (h + eps), NOT bounded to [0,1] -- unlike the other
      two features, deliberately left unnormalized since an object's
      plausible aspect ratio has no natural upper bound the way a fraction
      does; the classifier's own stats_proj Linear layer can learn to scale
      it appropriately.
    """
    cx, cy, w, h, objectness_logit = box_logits.unbind(dim=-1)
    objectness = objectness_logit.sigmoid()
    box_area = (w * h).clamp(min=0.0, max=1.0)
    aspect_ratio = w / (h.abs() + 1e-6)
    return torch.stack([objectness, box_area, aspect_ratio], dim=-1)


class StatsConditionedClassHead(nn.Module):
    """Two-branch classifier that keeps box stats numerically relevant.

    Query embedding (1024-d) and box stats (3-d) are projected in separate
    branches before fusion, preventing the tiny 3-d stats signal from being
    drowned out by the high-dimensional query stream at initialization --
    ported from the mask-era design (see module docstring), which confirmed
    via a real training run that box/mask stats need this separate-branch
    treatment: a naive single-branch concat let the high-dimensional query
    stream numerically dominate a handful of well-behaved scalar features
    at initialization.

    box_stats is NOT normalized before stats_proj -- an nn.LayerNorm(3) was
    tried in the mask-era design and was actively harmful there: LayerNorm
    normalizes ACROSS the last dim, i.e. across each query's OWN stats
    relative to each OTHER, which subtracts out exactly the absolute-
    magnitude signal that matters (a genuinely-empty query's stats should
    be UNIFORMLY low, a real detection's UNIFORMLY high -- LayerNorm
    z-scores each triplet against its own mean/variance, so both cases can
    end up looking similarly "normalized" despite wildly different absolute
    confidence). box_stats' objectness/box_area components are bounded
    [0,1] by construction, so (as in the mask-era design) no normalization
    is applied before stats_proj.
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

    def forward(self, queries: torch.Tensor, box_stats: torch.Tensor) -> torch.Tensor:
        query_features = F.gelu(self.query_proj(self.query_norm(queries)))
        stats_features = F.gelu(self.stats_proj(box_stats))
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
    ) -> None:
        super().__init__()

        self.query_dim = query_dim
        self.num_queries = num_queries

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

        # Normalizes each block's query output before it's used for box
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

        # Per-query box regression: (cx, cy, w, h, objectness_logit) directly
        # from the query embedding -- no spatial feature map, no patch-token
        # dot-product (see module docstring, "BOX REGRESSION, NOT MASK
        # PREDICTION"). cx/cy/w/h are raw (unbounded) outputs; callers that
        # need [0,1]-clamped coordinates (e.g. for drawing/cropping) should
        # apply .sigmoid() themselves -- kept raw here so the L1/GIoU box
        # loss (criterion.py's loss_boxes) can operate on a smooth,
        # unsaturated regression target the way DETR's box head does.
        self.box_head = nn.Sequential(
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, 5, bias=True),
        )

        # See module docstring, "CLASS_HEAD -- CONDITIONED ON BOX STATS".
        # Separate normalized query/stats branches ensure the 3 box-derived
        # stats remain load-bearing rather than being numerically drowned
        # out by the 1024-d query embedding at initialization.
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

    def run_l2_blocks(self, fused_queries: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Plain joint self-attention over [queries; patch_tokens] at each
        of `self.blocks` -- no masked attention (see module docstring, "BOX
        REGRESSION, NOT MASK PREDICTION" for why EoMT-style masking/
        annealing was dropped alongside per-pixel mask prediction). Returns
        the FINAL block's query slice only: (B, num_queries, query_dim) --
        no per-block outputs are kept, since there's no deep supervision
        without the annealing curriculum that motivated it."""
        num_queries = fused_queries.shape[1]
        queries = fused_queries
        for block in self.blocks:
            x = torch.cat([queries, patch_tokens], dim=1)
            x = block(x)
            # Normalize the query slice of each block's output -- timm's
            # Block is pre-LN (LayerNorm only on each sub-layer's INPUT), so
            # the residual stream itself is otherwise never rescaled. Since
            # these queries get fed straight into fuse_queries next FRAME
            # via query_updater (a bare Linear with no norm of its own), an
            # unnormalized stream compounds in scale every block AND every
            # frame with nothing to pull it back down -- see self.norm's
            # docstring in __init__ for the full mechanism and the live-run
            # evidence that motivated this fix.
            queries = self.norm(x[:, :num_queries])
        return queries

    def predict_box_logits(self, queries: torch.Tensor) -> torch.Tensor:
        """queries: (B, num_queries, query_dim). Returns (B, num_queries, 5)
        -- (cx, cy, w, h, objectness_logit) per query, raw (unbounded)
        box_head output."""
        return self.box_head(queries)

    def predict_class_logits(self, queries: torch.Tensor, box_logits: torch.Tensor) -> torch.Tensor:
        """queries: (B, num_queries, query_dim). box_logits: (B,
        num_queries, 5) -- the SAME box logits this classifier's stats are
        computed from. Returns (B, num_queries) class logits (single value
        per query -- binary real-object-vs-no-object, see module docstring
        "CLASS_HEAD -- CONDITIONED ON BOX STATS" and __init__'s
        self.class_head)."""
        box_stats = box_stats_for_classifier(box_logits).to(queries)  # (B, num_queries, 3)
        return self.class_head(queries, box_stats)  # (B, num_queries)

    def forward_frame(
        self,
        patch_tokens: torch.Tensor,
        prev_output_queries: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Run one frame's worth of query propagation.

        Args:
            patch_tokens: (B, N, vggt_dim) this frame's patch tokens (already
                projected down to `query_dim` if `vggt_dim == query_dim`,
                otherwise projected internally -- see `forward`).
            prev_output_queries: (B, num_queries, query_dim) output queries
                from the previous frame, or None for the first frame.

        Returns:
            dict with "box_logits" (B, num_queries, 5) -- (cx, cy, w, h,
            objectness_logit), "class_logits" (B, num_queries) -- see
            predict_class_logits, and "output_queries" (B, num_queries,
            query_dim) to feed into the next frame.
        """
        batch_size = patch_tokens.shape[0]
        fused_queries = self.fuse_queries(prev_output_queries, batch_size)

        output_queries = self.run_l2_blocks(fused_queries, patch_tokens)

        box_logits = self.predict_box_logits(output_queries)
        class_logits = self.predict_class_logits(output_queries, box_logits)

        return {
            "box_logits": box_logits,
            "class_logits": class_logits,
            "output_queries": output_queries,
        }

    def forward(
        self,
        patch_tokens: torch.Tensor,
        patch_h: int,
        patch_w: int,
        initial_output_queries: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run query propagation over a full clip.

        Args:
            patch_tokens: (B, T, N, vggt_dim) patch tokens for every frame in
                the clip (T is the temporal/frame axis).
            patch_h, patch_w: patch grid dims (unused directly here now that
                there's no spatial feature map to build -- kept in the
                signature for call-site compatibility with QueryTracker.
                forward, which still needs them for other purposes).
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
            dict with "box_logits" (B, T, num_queries, 5) and "class_logits"
            (B, T, num_queries), both stacked over frames in temporal order,
            and "output_queries" (B, num_queries, query_dim) -- this clip's
            FINAL frame's output_queries, for a caller to pass as the NEXT
            call's initial_output_queries (windowed inference; see that
            arg's docstring above).
        """
        del patch_h, patch_w  # unused, see docstring
        batch_size, num_frames, _, _ = patch_tokens.shape
        projected = self.projection(patch_tokens)  # (B, T, N, query_dim)

        box_logits_per_frame = []
        class_logits_per_frame = []
        prev_output_queries = initial_output_queries
        for t in range(num_frames):
            frame_out = self.forward_frame(projected[:, t], prev_output_queries)
            box_logits_per_frame.append(frame_out["box_logits"])
            class_logits_per_frame.append(frame_out["class_logits"])
            prev_output_queries = frame_out["output_queries"]

        return {
            "box_logits": torch.stack(box_logits_per_frame, dim=1),
            "class_logits": torch.stack(class_logits_per_frame, dim=1),
            "output_queries": prev_output_queries,
        }

