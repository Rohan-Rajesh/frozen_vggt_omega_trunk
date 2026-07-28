"""
VidEoMT-style query-propagation/tracking head, operating on VGGT-Omega
aggregator patch tokens instead of DINOv2/DINOv3 patch tokens.

Module tree (names/shapes) matches the released VidEoMT checkpoint so its
weights can be warm-started via `load_state_dict(..., strict=False)`
(`strict=False` because `projection` has no VidEoMT counterpart -- it only
exists to adapt VGGT-Omega's 2048-dim cached features down to VidEoMT's
1024-dim query space).

See vggt_omega/utils patch_tokens.py for how patch tokens are produced, and
the VidEoMT integration notes in memory for the full design rationale
(query fusion formula, first-appearance Hungarian matching, why L1 blocks
are not ported, etc).
"""

import torch
import torch.nn as nn

from query_tracker.config import CONFIG
from query_tracker.layers import build_l2_blocks, build_upscale


class QueryHead(nn.Module):
    def __init__(
        self,
        vggt_dim: int = 2 * CONFIG.model.embed_dim,
        query_dim: int = CONFIG.model.query_dim,
        num_queries: int = CONFIG.model.num_queries,
        num_classes: int = CONFIG.model.num_classes,
        l2_depth: int = CONFIG.model.l2_depth,
        num_heads: int = CONFIG.model.query_num_heads,
        num_upscale_stages: int = 2,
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

        self.class_head = nn.Linear(query_dim, num_classes, bias=True)
        self.mask_head = nn.Sequential(
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, query_dim, bias=True),
            nn.GELU(),
            nn.Linear(query_dim, query_dim, bias=True),
        )
        self.upscale = build_upscale(dim=query_dim, num_stages=num_upscale_stages)

    def fuse_queries(self, prev_output_queries: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        """Q_t^F = Linear(Q_{t-1}^S) + Q^lrn. At t=0 (prev_output_queries is
        None) this reduces to just Q^lrn, per the design doc."""
        learned_queries = self.q.weight.unsqueeze(0).expand(batch_size, -1, -1)
        if prev_output_queries is None:
            return learned_queries
        return self.query_updater(prev_output_queries) + learned_queries

    def run_l2_blocks(self, fused_queries: torch.Tensor, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Joint self-attention over [fused_queries; patch_tokens]; only the
        refined query outputs are returned (refined patch tokens discarded,
        per the design doc)."""
        num_queries = fused_queries.shape[1]
        x = torch.cat([fused_queries, patch_tokens], dim=1)
        for block in self.blocks:
            x = block(x)
        return x[:, :num_queries]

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
    ) -> dict[str, torch.Tensor]:
        """Run one frame's worth of query propagation.

        Args:
            patch_tokens: (B, N, vggt_dim) this frame's patch tokens (already
                projected down to `query_dim` if `vggt_dim == query_dim`,
                otherwise projected internally -- see `forward`).
            patch_h, patch_w: patch grid dims for this frame (N == patch_h * patch_w).
            prev_output_queries: (B, num_queries, query_dim) output queries
                from the previous frame, or None for the first frame.

        Returns:
            dict with "class_logits" (B, num_queries, num_classes),
            "mask_logits" (B, num_queries, H_up, W_up), and "output_queries"
            (B, num_queries, query_dim) to feed into the next frame.
        """
        batch_size = patch_tokens.shape[0]
        fused_queries = self.fuse_queries(prev_output_queries, batch_size)

        output_queries = self.run_l2_blocks(fused_queries, patch_tokens)

        class_logits = self.class_head(output_queries)

        mask_embed = self.mask_head(output_queries)  # (B, num_queries, query_dim)
        upscaled_features = self.upscale_patch_tokens(patch_tokens, patch_h, patch_w)  # (B, D, H_up, W_up)
        mask_logits = torch.einsum("bqd,bdhw->bqhw", mask_embed, upscaled_features)

        return {
            "class_logits": class_logits,
            "mask_logits": mask_logits,
            "output_queries": output_queries,
        }

    def forward(self, patch_tokens: torch.Tensor, patch_h: int, patch_w: int) -> dict[str, torch.Tensor]:
        """Run query propagation over a full clip.

        Args:
            patch_tokens: (B, T, N, vggt_dim) patch tokens for every frame in
                the clip (T is the temporal/frame axis).
            patch_h, patch_w: patch grid dims (same for every frame in the clip).

        Returns:
            dict with "class_logits" (B, T, num_queries, num_classes) and
            "mask_logits" (B, T, num_queries, H_up, W_up), stacked over frames
            in temporal order.
        """
        batch_size, num_frames, _, _ = patch_tokens.shape
        projected = self.projection(patch_tokens)  # (B, T, N, query_dim)

        class_logits_per_frame = []
        mask_logits_per_frame = []
        prev_output_queries = None
        for t in range(num_frames):
            frame_out = self.forward_frame(
                projected[:, t], patch_h, patch_w, prev_output_queries
            )
            class_logits_per_frame.append(frame_out["class_logits"])
            mask_logits_per_frame.append(frame_out["mask_logits"])
            prev_output_queries = frame_out["output_queries"]

        return {
            "class_logits": torch.stack(class_logits_per_frame, dim=1),
            "mask_logits": torch.stack(mask_logits_per_frame, dim=1),
        }
