"""
Fixes a gap in the vendored vggt_omega.models.aggregator.Aggregator's own
weight init: Aggregator.init_weights() only initializes camera_token/
register_token, not the LayerScale.gamma or LinearKMaskedBias.bias_mask
submodules inside frame_blocks/inter_frame_blocks. Both are allocated
uninitialized:

- LayerScale.gamma is `torch.empty(dim)` -- genuinely uninitialized memory,
  never overwritten unless `reset_parameters()` is called.
- LinearKMaskedBias.bias_mask is pre-filled with `math.nan` as a
  placeholder, meant to be overwritten with 0/1 values by init_weights_vit
  (which patch_embed's DinoVisionTransformer does call, but only for its own
  blocks -- not for the aggregator's frame_blocks/inter_frame_blocks).

This never matters in real usage: loading the real released VGGT-Omega
checkpoint overwrites every parameter and buffer (both are included in
state_dict) with trained, finite values. It only matters when constructing
a bare Aggregator() without loading real weights (tests, quick shape/
plumbing checks, experimentation) -- in that case the forward pass can
silently produce NaN, nondeterministically (uninitialized memory contents
vary run to run), which is exactly what happened while building
query_tracker/train.py's test fixtures.

Not fixed in vggt_omega itself (kept vendored/unmodified) -- this lives in
query_tracker/ as the fix for our own callers that need a randomly-usable
Aggregator without a checkpoint.
"""

import torch.nn as nn

from vggt_omega.models.aggregator import Aggregator
from vggt_omega.models.layers import LayerScale, LinearKMaskedBias


def init_bare_aggregator(aggregator: Aggregator) -> Aggregator:
    """Initializes frame_blocks/inter_frame_blocks' LayerScale and
    LinearKMaskedBias submodules, which Aggregator.init_weights() leaves
    uninitialized. Call this after constructing a bare `Aggregator()` that
    will NOT have a real checkpoint loaded into it (e.g. for tests or
    shape/plumbing checks) -- real checkpoint loading via
    `load_state_dict` overwrites these values regardless, so this is a
    no-op (safe, just wasted work) if called before loading real weights.
    """
    for module in aggregator.modules():
        if isinstance(module, LayerScale):
            module.reset_parameters()
        if isinstance(module, LinearKMaskedBias) and module.bias is not None:
            out_features = module.out_features
            module.bias_mask.fill_(1)
            module.bias_mask[out_features // 3 : 2 * out_features // 3].fill_(0)
    return aggregator
