"""
Uncertainty-guided point sampling, reimplemented in plain torch (no
detectron2, per this repo's stated policy -- see ytvis_dataloader.py).

Ported from detectron2.projects.point_rend.point_features:
get_uncertain_point_coords_with_randomness, point_sample, and the
Mask2Former/VidEoMT calculate_uncertainty helper. Semantics preserved
exactly: oversample random points, keep the most uncertain ones (logits
closest to the decision boundary), then top up with fresh random points so
some purely-random coverage remains even late in training when most points
become confidently classified.
"""

import torch
import torch.nn.functional as F


def point_sample(inputs: torch.Tensor, point_coords: torch.Tensor, align_corners: bool = False) -> torch.Tensor:
    """inputs: (N, C, H, W). point_coords: (N, P, 2) in [0, 1]. Returns (N, C, P)."""
    grid = 2.0 * point_coords - 1.0
    grid = grid.unsqueeze(2)  # (N, P, 1, 2), grid_sample expects (N, H_out, W_out, 2)
    sampled = F.grid_sample(inputs, grid, align_corners=align_corners)  # (N, C, P, 1)
    return sampled.squeeze(3)


def calculate_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    """logits: (R, 1, ...). Returns (R, 1, ...) uncertainty scores (higher =
    more uncertain, i.e. closer to the sigmoid decision boundary at 0)."""
    assert logits.shape[1] == 1
    return -torch.abs(logits)


@torch.no_grad()
def get_uncertain_point_coords_with_randomness(
    coarse_logits: torch.Tensor,
    uncertainty_func,
    num_points: int,
    oversample_ratio: float,
    importance_sample_ratio: float,
) -> torch.Tensor:
    """coarse_logits: (N, 1, H, W). Returns (N, num_points, 2) point coords in [0, 1].

    Samples `num_points * oversample_ratio` random candidates, keeps the
    `importance_sample_ratio` fraction with highest uncertainty, and fills
    the remainder with fresh random points (so coverage isn't purely
    boundary-focused).
    """
    assert oversample_ratio >= 1
    assert 0 <= importance_sample_ratio <= 1
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device)
    point_logits = point_sample(coarse_logits, point_coords, align_corners=False)
    point_uncertainties = uncertainty_func(point_logits)

    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points

    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device)
    idx += shift[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(num_boxes, num_uncertain_points, 2)

    if num_random_points > 0:
        random_coords = torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device)
        point_coords = torch.cat([point_coords, random_coords], dim=1)

    return point_coords
