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

OBJECTNESS, NOT RECONSTRUCTABILITY -- THE PER-FRAME CLASS_HEAD IS GONE
-----------------------------------------------------------------------
This head used to carry a per-frame `class_head` answering "is this query
a reconstructable object?" once per query PER FRAME. That has been removed
and replaced by two separate, better-posed signals:

  1. `objectness_logit` (box_head's own 5th output, supervised directly by
     criterion.py's loss_objectness): a PER-FRAME, PER-QUERY "is there a
     real object in this query slot in this frame?" This is a presence/
     occupancy question a single frame genuinely can answer, and it is
     what suppresses empty query slots inside an inference window (see
     postprocess.py) -- a job that must happen BEFORE tracks exist.

  2. `TrackClassHead` (query_tracker/track_class_head.py): a CLIP-LEVEL
     "is this whole track reconstructable?", scored once per assembled
     track from its full box trajectory. See that module's docstring for
     why reconstructability is not a per-frame question at all -- the
     annotation pipeline watches an object across a whole clip and emits
     ONE verdict, and the old per-frame formulation's T independent
     answers were then collapsed by a fixed, unlearned `.mean(dim=0)`.

The earlier free-floating classifier (`class_logit =
Linear(query_embedding)`) reproducibly collapsed to constant no-object
under heavy class imbalance (eos_coef sweeps, LogitNorm, focal loss,
dedicated weight_decay all tried and failed -- see criterion.py's "NO
CLASSIFICATION LOSS" for that history), and the stats-conditioned
replacement was a fix for that specific failure. Both are now obsolete,
and the imbalance that caused the collapse is structurally reduced rather
than merely reweighted: objectness answers an easy, well-posed per-frame
question, while the hard reconstructability question moved to a
near-balanced per-TRACK problem (measured 3753 accepted : 3301 rejected --
see track_class_head.py's "WHY SO SMALL").
"""

import torch
import torch.nn as nn

from query_tracker.config import CONFIG
from query_tracker.layers import build_l2_blocks


def objectness_logits_from_boxes(box_logits: torch.Tensor) -> torch.Tensor:
    """box_logits: (..., num_queries, 5) -- (cx, cy, w, h,
    objectness_logit). Returns (..., num_queries): just the raw
    objectness_logit slice.

    Kept as a named accessor rather than an inline `[..., 4]` at every call
    site so the box_logits layout is documented in exactly one place -- the
    5th channel's meaning (per-frame "is a real object in this query slot")
    is load-bearing for postprocess.py's window-level filtering and for
    criterion.py's loss_objectness, and a silent index change here would
    break both in ways that look like a training problem rather than a
    layout bug."""
    return box_logits[..., 4]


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

        # No class_head here any more -- per-frame "is this reconstructable"
        # was a question no single frame could answer (see module docstring,
        # "OBJECTNESS, NOT RECONSTRUCTABILITY"). Per-frame occupancy is
        # box_head's objectness_logit; clip-level reconstructability is
        # track_class_head.TrackClassHead, scored after track assembly.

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
            objectness_logit) -- and "output_queries" (B, num_queries,
            query_dim) to feed into the next frame. No per-frame class
            logits: see module docstring, "OBJECTNESS, NOT
            RECONSTRUCTABILITY".
        """
        batch_size = patch_tokens.shape[0]
        fused_queries = self.fuse_queries(prev_output_queries, batch_size)

        output_queries = self.run_l2_blocks(fused_queries, patch_tokens)

        box_logits = self.predict_box_logits(output_queries)

        return {
            "box_logits": box_logits,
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
            dict with "box_logits" (B, T, num_queries, 5) stacked over
            frames in temporal order, "output_queries_per_frame"
            (B, T, num_queries, query_dim) -- every frame's query embedding,
            the model's only appearance signal -- and "output_queries"
            (B, num_queries,
            query_dim) -- this clip's FINAL frame's output_queries, for a
            caller to pass as the NEXT call's initial_output_queries
            (windowed inference; see that arg's docstring above).

            No "class_logits": per-frame reconstructability classification
            was removed (see module docstring, "OBJECTNESS, NOT
            RECONSTRUCTABILITY"). Per-frame occupancy lives in
            box_logits[..., 4] (see objectness_logits_from_boxes);
            clip-level reconstructability is scored separately by
            track_class_head.TrackClassHead after track assembly.
        """
        del patch_h, patch_w  # unused, see docstring
        batch_size, num_frames, _, _ = patch_tokens.shape
        projected = self.projection(patch_tokens)  # (B, T, N, query_dim)

        box_logits_per_frame = []
        output_queries_per_frame = []
        prev_output_queries = initial_output_queries
        for t in range(num_frames):
            frame_out = self.forward_frame(projected[:, t], prev_output_queries)
            box_logits_per_frame.append(frame_out["box_logits"])
            output_queries_per_frame.append(frame_out["output_queries"])
            prev_output_queries = frame_out["output_queries"]

        return {
            "box_logits": torch.stack(box_logits_per_frame, dim=1),
            # EVERY frame's query embedding, not just the last. These carry
            # the only APPEARANCE information in the model -- what the object
            # actually is, its texture/material -- which a 4-number box
            # cannot express. Reconstructability failure modes like glass,
            # thin wire-like structure or featureless surfaces are invisible
            # in a box trajectory but present here, so utils/
            # build_track_cache.py projects these down and feeds them to
            # TrackClassHead (see track_class_head.py's APPEARANCE section).
            # Previously discarded: the loop overwrote prev_output_queries
            # and only the final frame's survived.
            "output_queries_per_frame": torch.stack(output_queries_per_frame, dim=1),
            "output_queries": prev_output_queries,
        }

