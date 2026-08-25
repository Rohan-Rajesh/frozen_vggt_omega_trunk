import torch

from vggt_omega.models.aggregator import Aggregator


def frames_to_patch_tokens(
    aggregator: Aggregator, images: torch.Tensor, return_aggregator_outputs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor | None], int]:
    """Run the aggregator on a batch of frames and return patch tokens only.

    Runs `images` through `aggregator`, takes the final cached layer, and
    strips the leading camera/register tokens, leaving only patch tokens.

    Args:
        aggregator: An `Aggregator` instance (weights already loaded by the caller).
        images: `(B, T, 3, H, W)` or `(T, 3, H, W)` preprocessed frame batch.
        return_aggregator_outputs: if True, also returns the raw
            `(aggregated_tokens_list, patch_token_start)` the aggregator
            itself produced, so a caller that ALSO needs camera_head/
            dense_head outputs (see query_tracker/query_tracker.py's
            depth/pose plumbing for the temporal-consistency loss) can feed
            them those cached layers directly instead of running a second,
            duplicate aggregator forward pass just to get them.

    Returns:
        Patch tokens of shape `(B, T, N, C)`, where `N` is the number of
        patches per frame and `C = 2 * aggregator embed_dim`. If
        `return_aggregator_outputs`, returns `(patch_tokens,
        aggregated_tokens_list, patch_token_start)` instead.

    Uses `torch.no_grad()`, not `torch.inference_mode()`: the aggregator
    itself never needs a backward pass (its params are frozen wherever this
    is used for training, e.g. QueryTracker), but `inference_mode` tensors
    can never re-enter autograd even downstream through modules that DO
    require grad -- e.g. QueryHead's trainable `projection` layer consuming
    these patch tokens as its input would hit "Inference tensors cannot be
    saved for backward" under `inference_mode`. `no_grad` avoids building a
    graph for the aggregator's own (frozen) weights while still producing
    normal tensors that downstream trainable layers can backprop through.
    """
    if images.dim() == 4:
        images = images.unsqueeze(0)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            aggregated_tokens_list, patch_token_start = aggregator(images)

        final_tokens = aggregated_tokens_list[-1]
        if final_tokens is None:
            raise ValueError("Aggregator did not cache the final layer.")

        patch_tokens = final_tokens[:, :, patch_token_start:].contiguous()

    if return_aggregator_outputs:
        return patch_tokens, aggregated_tokens_list, patch_token_start
    return patch_tokens

