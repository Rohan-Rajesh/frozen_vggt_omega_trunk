"""
Layers for the L2 query-refinement blocks and mask upscaling head, built to
match VidEoMT's module tree exactly (submodule names, shapes, defaults) so
its pretrained weights can be warm-started via `load_state_dict`.

The L2 blocks are `timm.models.vision_transformer.Block` directly (verified
to reproduce VidEoMT's checkpoint structure byte-for-byte with
`init_values` set, `qkv_bias=True`, default `qk_norm=False`) rather than a
hand-rolled reimplementation, to avoid any risk of submodule-name drift
breaking the warm-start load.
"""

import torch
import torch.nn as nn
from timm.layers import LayerNorm2d
from timm.models.vision_transformer import Block


def build_l2_blocks(dim: int = 1024, num_heads: int = 16, depth: int = 4, mlp_ratio: float = 4.0) -> nn.ModuleList:
    return nn.ModuleList(
        [
            Block(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                init_values=1e-5,
            )
            for _ in range(depth)
        ]
    )


def block_forward_with_attn_mask(block: Block, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    """Reproduces `timm.models.vision_transformer.Block.forward`'s residual
    structure, but threads `attn_mask` into the attention call -- `Block.
    forward` itself takes no such argument even though `Block.attn.forward`
    (an SDPA-style additive mask, see `timm.models.vision_transformer.
    Attention.forward`) does. Needed for masked attention/mask annealing
    (see run_l2_blocks in query_head.py): attn_mask is None outside masking
    (identical to calling block(x) directly)."""
    x = x + block.drop_path1(block.ls1(block.attn(block.norm1(x), attn_mask=attn_mask)))
    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
    return x


class ScaleBlock(nn.Module):
    """2x spatial upsample: ConvTranspose2d -> GELU -> depthwise Conv2d -> LayerNorm2d."""

    def __init__(self, dim: int = 1024) -> None:
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=False)
        self.norm = LayerNorm2d(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm(x)
        return x


def build_upscale(dim: int = 1024, num_stages: int = 2) -> nn.Sequential:
    """Each stage doubles spatial resolution; `num_stages=2` -> 4x total."""
    return nn.Sequential(*[ScaleBlock(dim) for _ in range(num_stages)])

