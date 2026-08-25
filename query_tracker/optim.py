"""
Optimizer + LR schedule for training QueryTracker, matching VidEoMT's
train_net_video.py setup:

- AdamW, base_lr=1e-4, weight_decay=0.05, PyTorch-default betas/eps.
- Effective batch size 8 videos, max_iters=60000.
- Layer-wise LR decay (LLRD=0.6) on the aggregator ("backbone") only.
  Non-backbone params (QueryHead's q, query_updater, L2 blocks, mask_head,
  upscale, projection) all get the flat base_lr.
- TwoStageWarmupPolySchedule: non-backbone params warm up linearly over
  steps [0, 500] then poly-decay (power 0.9); backbone params are frozen
  (lr=0) for steps [0, 500], warm up linearly over [500, 1500], then
  poly-decay for the remainder.

class_head (QueryHead.class_head, reintroduced -- see query_head.py's and
criterion.py's module docstrings, "CLASS_HEAD, TAKE TWO"/"CLASSIFIER, TAKE
TWO") falls into the same flat non-backbone param group as every other
QueryHead submodule, no dedicated param group or weight_decay override. An
EARLIER, differently-scoped class_head needed a dedicated stronger
weight_decay to fight unbounded weight/logit growth and still collapsed to
predicting no-object regardless -- that param group (and CONFIG.optim.
class_head_weight_decay) was removed along with that class_head. The new
class_head is conditioned on mask-derived stats specifically so it can't
repeat that collapse (see query_head.py's module docstring), so there's no
evidence yet that it needs special-cased regularization; revisit only if a
real run shows otherwise.

IMPORTANT -- current scope: the aggregator is frozen by default in
QueryTracker (requires_grad=False) and is being kept that way for now, so
`get_llrd_param_groups` always yields zero backbone param groups today --
LLRD and the backbone half of the two-stage schedule are both inert. All of
QueryHead (queries, query_updater, the 4 L2 blocks, mask_head, upscale,
projection) falls into the single non-backbone group and trains at flat
base_lr with the [0, 500]-step warmup + poly decay.

Note this is a deliberate deviation from VidEoMT's original scheme, where L2
is the backbone ViT's own last 4 layers (so it *would* get an LLRD-scaled
LR, not the flat base_lr). Here, QueryHead.blocks is a freshly-initialized
stack appended after the (currently frozen) aggregator, not a repurposing of
the aggregator's own layers -- so it's grouped with the other new,
randomly-initialized head params instead.

If/when the aggregator is unfrozen for end-to-end finetuning,
`get_llrd_param_groups` will start producing real per-depth backbone groups
(keyed off `aggregator.frame_blocks[i]`/`aggregator.inter_frame_blocks[i]`,
both treated as depth `i`, scale `LLRD ** (depth - 1 - i)`) and the
backbone half of the schedule will activate -- but at that point VGGT's own
LR schedule for the aggregator should be ported in instead of reusing this
one as-is, per Rohan's plan.

VidEoMT also lists a `pose_encoder` among the non-backbone flat-LR params;
this codebase has no such component (not ported, per the integration
notes), so it's omitted here.
"""

import torch

from query_tracker.config import CONFIG


def get_llrd_param_groups(
    model: torch.nn.Module,
    base_lr: float = CONFIG.optim.base_lr,
    weight_decay: float = CONFIG.optim.weight_decay,
    llrd: float = CONFIG.optim.llrd,
) -> list[dict]:
    """Build per-parameter-group config: LLRD-scaled groups for
    `model.aggregator`'s frame/inter-frame blocks (keyed by depth), one
    catch-all group for the rest of the aggregator at the smallest LLRD
    scale, and one flat-lr group for everything else (QueryHead).

    Each group carries `is_backbone` (bool) so the scheduler can apply the
    two-stage warmup split, and `lr` set to its final (post-warmup) peak LR
    -- the scheduler multiplies this by a time-dependent factor.

    Only parameters with `requires_grad=True` are included, so freezing the
    aggregator (the QueryTracker default) yields zero backbone groups with
    any params in them, not zero-LR groups with dead params sitting in the
    optimizer.
    """
    aggregator = model.aggregator
    depth = aggregator.depth

    # depth -> list[Parameter], for frame_blocks[i] and inter_frame_blocks[i] combined.
    per_depth_params: dict[int, list[torch.nn.Parameter]] = {i: [] for i in range(depth)}
    backbone_other_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    for block_list_name in ("frame_blocks", "inter_frame_blocks"):
        block_list = getattr(aggregator, block_list_name)
        for i, block in enumerate(block_list):
            for param in block.parameters():
                if param.requires_grad:
                    per_depth_params[i].append(param)
                    seen_ids.add(id(param))

    for param in aggregator.parameters():
        if param.requires_grad and id(param) not in seen_ids:
            backbone_other_params.append(param)
            seen_ids.add(id(param))

    non_backbone_params = [
        param for param in model.parameters() if param.requires_grad and id(param) not in seen_ids
    ]

    param_groups = []

    for i in range(depth):
        params = per_depth_params[i]
        if not params:
            continue
        scale = llrd ** (depth - 1 - i)
        param_groups.append({
            "params": params,
            "lr": base_lr * scale,
            "weight_decay": weight_decay,
            "is_backbone": True,
        })

    if backbone_other_params:
        scale = llrd ** (depth - 1)
        param_groups.append({
            "params": backbone_other_params,
            "lr": base_lr * scale,
            "weight_decay": weight_decay,
            "is_backbone": True,
        })

    if non_backbone_params:
        param_groups.append({
            "params": non_backbone_params,
            "lr": base_lr,
            "weight_decay": weight_decay,
            "is_backbone": False,
        })

    return param_groups


def build_optimizer(
    model: torch.nn.Module,
    base_lr: float = CONFIG.optim.base_lr,
    weight_decay: float = CONFIG.optim.weight_decay,
    llrd: float = CONFIG.optim.llrd,
) -> torch.optim.AdamW:
    param_groups = get_llrd_param_groups(model, base_lr=base_lr, weight_decay=weight_decay, llrd=llrd)
    # betas/eps left at PyTorch defaults (0.9, 0.999 / 1e-8), per spec.
    return torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)


class TwoStageWarmupPolySchedule(torch.optim.lr_scheduler.LambdaLR):
    """Non-backbone groups: linear warmup [0, warmup_steps[0]], then poly decay.
    Backbone groups: lr=0 for [0, warmup_steps[0]], linear warmup
    [warmup_steps[0], warmup_steps[1]], then poly decay.

    Each optimizer param group must carry an "is_backbone" bool (as produced
    by `get_llrd_param_groups`/`build_optimizer`).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        max_iters: int,
        warmup_steps: tuple[int, int] = (
            CONFIG.optim.warmup_steps_non_backbone,
            CONFIG.optim.warmup_steps_backbone,
        ),
        poly_power: float = CONFIG.optim.poly_power,
    ) -> None:
        self.max_iters = max_iters
        self.non_backbone_warmup = warmup_steps[0]
        self.backbone_freeze_until = warmup_steps[0]
        self.backbone_warmup_until = warmup_steps[0] + warmup_steps[1]
        self.poly_power = poly_power

        is_backbone_flags = [bool(group.get("is_backbone", False)) for group in optimizer.param_groups]
        lr_lambdas = [
            self._backbone_lambda if is_backbone else self._non_backbone_lambda
            for is_backbone in is_backbone_flags
        ]
        super().__init__(optimizer, lr_lambda=lr_lambdas)

    def _poly_decay(self, step: int, decay_start: int) -> float:
        remaining = max(self.max_iters - decay_start, 1)
        progress = min(max(step - decay_start, 0) / remaining, 1.0)
        return (1.0 - progress) ** self.poly_power

    def _non_backbone_lambda(self, step: int) -> float:
        if step < self.non_backbone_warmup:
            return step / max(self.non_backbone_warmup, 1)
        return self._poly_decay(step, self.non_backbone_warmup)

    def _backbone_lambda(self, step: int) -> float:
        if step < self.backbone_freeze_until:
            return 0.0
        if step < self.backbone_warmup_until:
            span = max(self.backbone_warmup_until - self.backbone_freeze_until, 1)
            return (step - self.backbone_freeze_until) / span
        return self._poly_decay(step, self.backbone_warmup_until)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    max_iters: int = CONFIG.train.max_iters,
    warmup_steps: tuple[int, int] = (
        CONFIG.optim.warmup_steps_non_backbone,
        CONFIG.optim.warmup_steps_backbone,
    ),
    poly_power: float = CONFIG.optim.poly_power,
) -> TwoStageWarmupPolySchedule:
    return TwoStageWarmupPolySchedule(
        optimizer, max_iters=max_iters, warmup_steps=warmup_steps, poly_power=poly_power
    )

