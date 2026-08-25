"""
Trimmed VideoSetCriterion: mask BCE + mask dice + a binary classification
loss (see "CLASSIFIER, TAKE TWO" below), no contrastive/multi-view-
consistency losses, ported from VidEoMT's criterion_videomt.py.

Adapted for this codebase (see the VidEoMT integration notes in memory):

- No detectron2. Point sampling (point_sample,
  get_uncertain_point_coords_with_randomness) is reimplemented in
  query_tracker/point_sampling.py rather than imported.
- No distributed training support (is_dist_avail_and_initialized/
  get_world_size dropped) -- single-process training only, for now.
- Matcher is ConsistentHungarianMatcher (query_tracker/consistent_matcher.py),
  which returns exactly one (pred_idx, gt_idx) pair per clip (gt_idx indexes
  the GT track list, valid across all T frames -- see that module's
  docstring), not VidEoMT's per-flattened-frame duplicated indices. Losses
  are computed over ALL T frames for every matched (query, track) pair,
  using the GT track's full (T, H, W) mask stack (all-zero in frames the
  track is absent) -- this matches VidEoMT's own loss_masks behavior exactly
  and needs no extra per-track active-span bookkeeping.
- outputs use this repo's own key names ("mask_logits", not VidEoMT's
  "pred_masks").
- Deep supervision (outputs["aux_outputs"], one dict per L2 block excluding
  the final one, only populated when mask annealing is enabled -- see
  query_head.py's run_l2_blocks/forward) reuses the FINAL layer's matcher
  indices for every aux layer rather than re-matching per layer, matching
  standard DETR/Mask2Former deep-supervision convention: intermediate
  predictions are supervised against whichever GT track the final layer
  matched that query to, since re-running Hungarian matching per layer would
  let different layers disagree on which query represents which track.

NO CLASSIFICATION LOSS / NO class_head (removed entirely) -- HISTORICAL
-----------------------------------------------------------------------
An earlier version of this model had no classifier at all. A 2-class
softmax class_head was tried extensively and reproducibly collapsed to
predicting no-object for every query regardless of input, across every
loss-shape/regularization variant attempted: eos_coef sweeps
(0.1/0.05/0.01/0.001), LogitNorm (Wei et al., ICML 2022 -- direction-only
normalization is structurally broken for a 2-class head: any [-x,+x] logit
pair normalizes to the SAME fixed point regardless of x, permanently
capping trained-on confidence and zeroing class_head's gradient in exactly
the direction training pushes toward), focal loss (Lin et al., RetinaNet --
(1-p_t)^gamma AMPLIFIES gradient on uncertain examples rather than just
down-weighting confident ones, which under this task's severe ~150:1
no-object:real-class query imbalance collapsed output_queries itself to a
single point shared across all queries), and a dedicated stronger
weight_decay on class_head alone (still climbing unboundedly even at 60x
the flat rate). The root cause: under that imbalance, "always predict
no-object" is the genuine loss-minimizing solution for an INDEPENDENT
learned classifier (one with no structural link to any other reliably-
trained signal), so no amount of loss reweighting/regularization fixed it.
class_head was removed entirely and keep/discard was decided purely by MASK
CONFIDENCE (postprocess.py's mask_confidence_scores) for a while -- see the
class-collapse investigation in memory for that history.

MASK-ONLY SUPERVISION TURNED OUT WORSE, NOT BETTER
-----------------------------------------------------------------------
Removing class_head created a new gap: loss_masks (see below) only ever
supervises MATCHED queries (the 1-3 per clip the matcher assigned to a real
GT track) -- the other unmatched queries get NO mask-loss gradient at all
unless given one explicitly, so nothing trained them toward low mask
confidence. `loss_empty_mask`/`loss_empty_mask_peak` (see loss_masks) were
added to fix this: every UNMATCHED query supervised with a BCE-toward-zero
target on its own mask, later refined (top-k peak, then per-blob-size-scaled
k -- see "FIXED K WASN'T ENOUGH EITHER" below) to catch small-then-larger
confident blobs a whole-mask mean BCE couldn't see. Even after those fixes,
a real 55k-iteration checkpoint (debug_eval.py) still showed 100+ confident
false-positive detections per video, INCLUDING on a video with 0 GT tracks
(pure background, still 104 kept detections, scores up to 0.97, all
IoU=0.0000) -- unconditional background hallucination that no amount of
mask-shape-only loss tuning fixed. Comparing against VidEoMT's own criterion
(criterion_videomt.py) explains why: it has NO empty-mask loss at all and
never needed one, because its classifier (loss_labels, eos_coef-weighted CE)
independently gates keep/discard, fully DECOUPLED from mask shape -- a query
can produce an arbitrarily confident, large, sharp mask and still get
discarded if the classifier correctly calls it no-object. This repo's
mask-only architecture had no such decoupled channel: mask_confidence_scores
IS the mask, so "learn to look empty" and "learn to be a good mask when you
matter" were the same optimization target for the ~197-199 unmatched
queries' worth of gradient, which is a structurally harder problem than a
real classifier's, not an easier one. See the class-collapse investigation
in memory for the full comparison against criterion_videomt.py.

CLASSIFIER, TAKE TWO -- CONDITIONED ON MASK STATS, NOT FREE-FLOATING
-----------------------------------------------------------------------
Given the above, a classifier was reintroduced (query_head.py's class_head)
-- but scoped differently from the original so it can't repeat that first
collapse. The original failed because `class_logit = Linear(query_embedding)`
has NO structural link to anything else the model reliably learns, so
"always predict no-object" was a perfectly self-consistent, loss-minimizing
fixed point under the query imbalance. The new class_head is
`class_logit = MLP(concat(query_embedding, mask_confidence_score,
fg_pixel_fraction, max_prob))` (see query_head.py's mask_stats_for_classifier
/predict_class_logits) -- conditioned on mask-derived stats that the mask
branch already trains reliably (matched-query IoU 0.75-0.95 throughout every
prior run). A constant no-object output would now have to contradict those
input features for the 1-3 real-object queries per clip, which the mask
branch's own well-trained gradient actively resists; the classifier's job
is reduced to learning a decision boundary over 3 well-behaved scalar
features plus context, not an independent, uninformed ~150:1-imbalanced
classification problem. `loss_class` (see loss_labels below) trains it with
class_eos_coef-weighted BCE -- the same eos_coef rebalancing idea VidEoMT
uses and the ORIGINAL class_head also used (and which alone did not save
it) -- the difference this time is the conditioning, not the loss weighting.

`num_queries` was also lowered from 200 to 20 in this same change (see
config.py's ModelConfig.num_queries docstring) -- directly shrinking the
no-object:real-class imbalance ~10x, complementary to (not a substitute for)
the classifier's structural fix.

loss_empty_mask/loss_empty_mask_peak are KEPT, not removed, even with the
classifier back: they still give unmatched queries' MASK branch a reason to
shrink toward empty, which should make the classifier's job even easier (a
mask that's already trending toward all-zero produces mask stats that
obviously read as no-object) -- the classifier is an added, independently-
gated safety net, not a replacement for that mask-side pressure.

EMPTY-MASK SUPERVISION FOR UNMATCHED QUERIES
-----------------------------------------------
loss_masks (see below) only ever point-sample-supervises MATCHED queries
via loss_mask/loss_dice. `loss_empty_mask`/`loss_empty_mask_peak` supervise
the remaining UNMATCHED queries' masks toward all-zero -- see "MASK-ONLY
SUPERVISION TURNED OUT WORSE, NOT BETTER" above for why this alone wasn't
sufficient to prevent false positives, and "CLASSIFIER, TAKE TWO" for why
they're kept anyway now that loss_class also exists.

MEAN-BCE ALONE WASN'T ENOUGH -- ADDED A TOP-K PEAK PENALTY
--------------------------------------------------------------
A later real run showed loss_empty_mask converging to a very small value
(~0.002-0.005) while unmatched queries' mask_confidence_scores (see
postprocess.py) STAYED HIGH -- frac > keep_threshold went from 0.13-0.52
back up to 0.60-0.87. The mechanism: `loss_empty_mask`'s mean-BCE-over-ALL-
pixels can be driven near zero by a query that's confidently background
almost everywhere, EVEN IF it keeps one small, sharp, confidently-foreground
blob -- the many correct background pixels dominate the mean and swamp the
few wrong ones. But mask_confidence_scores is computed over a DIFFERENT,
much smaller denominator (only the pixels that already cross
mask_threshold), so that same small confident blob scores high there. The
loss and the eval-time metric were measuring different things, so
minimizing one didn't fix the other. Fixed by adding `loss_empty_mask_peak`
(see loss_masks): a BCE-toward-zero penalty on the mean of each unmatched
query's TOP-K highest-probability pixels specifically (a soft proxy for "the
peak region a keep-threshold would fire on"), which directly penalizes
exactly the failure mode observed -- unlike the whole-mask mean, a small
confident blob can no longer hide.

FIXED K WASN'T ENOUGH EITHER -- K NOW SCALES WITH BLOB SIZE
--------------------------------------------------------------
A real 55k-iteration checkpoint (see debug_eval.py / the class-collapse
investigation in memory) showed the SAME failure mode recurring at a larger
scale: a video with 0 GT tracks (pure background) still kept 100+
detections post-NMS/min-area-filter, several at 500-68000 total foreground
pixels (summed over 5 frames) and IoU=0.0000 against anything. With
empty_mask_peak_k fixed at 50, only a query's single worst 50 pixels (out of
T*H*W = 5*128*128 = 81920 total) got the strong per-pixel BCE penalty --
0.06% of the mask. A model that produces a LARGE confident blob (hundreds to
tens of thousands of pixels) dilutes past a fixed k=50 exactly the same way
it dilutes past loss_empty_mask's whole-mask mean; the peak loss just fixed
the SMALL-blob case and the model adapted by producing bigger ones instead.
Fixed by making k scale with each query's OWN foreground pixel count (see
top_k_peak_ce_loss's `k_fraction`/`k_min` args): k_i = max(k_min,
ceil(k_fraction * fg_pixel_count_i)), where fg_pixel_count_i is that query's
count of pixels already above mask_threshold (the same population
mask_confidence_scores averages over at eval time) -- so the peak penalty
now covers a consistent FRACTION of whatever confident region a query
produces, however large, rather than a fixed absolute pixel budget.

CLASSIFIER LOSS: TWO BUGS FOUND ON THE FIRST REAL RUN
-----------------------------------------------------------------------
A run through iter 9080 showed UNMATCHED queries' classifier_score
(postprocess.py) with frac_above_keep_threshold PINNED AT EXACTLY 1.0000
across every logged snapshot -- every single unmatched query scored above
keep_threshold, worse than mask-confidence-only scoring ever got. Two
issues found, fixed together (not yet independently ablated):

1. loss_labels' normalization was WRONG. It flattened each query's T
   per-frame logits before summing, then divided by num_masks/
   num_empty_masks (which count QUERIES, not query-frames) -- silently
   inflating loss_class by a factor of T=5 relative to every other loss's
   convention (sigmoid_ce_loss means over each row's own elements FIRST,
   THEN sums over rows, THEN divides by a query-count normalizer). Fixed to
   match that convention: `.mean(dim=1).sum() / normalizer`, mean over each
   query's T frames first.
2. loss_class_weight (2.0) was likely too small to compete under
   grad_clip_max_norm=0.1's GLOBAL clip -- loss_class was already the
   smallest weighted term in the log (0.16-0.27) next to loss_dice
   (0.39-0.55, weight 1.0 but much larger raw magnitude) and loss_aux_total
   (2.0-2.7, several loss terms' worth of deep supervision). Raised to 20.0
   (loss_mask_weight's scale) so the classifier's gradient isn't
   structurally disadvantaged relative to the mask branch under the shared
   clip. See CriterionConfig.loss_class_weight's docstring for the full
   reasoning.

TEMPORAL CONSISTENCY (loss_temporal_consistency below)
-----------------------------------------------------------------------
Even with matched-query IoU/classifier separation looking healthy in
training diagnostics, real inference video showed masks jittering/changing
shape every frame, and occasionally a real object's mask appearing to
"jump" between query slots across a long video (see the windowed-inference
investigation in visualize.py/memory). Nothing in loss_mask/loss_dice
penalizes frame-to-frame INCONSISTENCY -- each frame's mask is supervised
independently against that frame's own GT, so a model can satisfy every
per-frame loss term while still flickering between similarly-plausible
mask shapes frame to frame, since nothing says "this frame's mask should
resemble the previous frame's."

VidEoMT's own criterion (criterion_videomt.py) has an analogous
loss_multiview_consistency: it warps a matched query's mask from an anchor
frame into a VIEWPOINT-DIVERSE partner frame (farthest camera center within
the clip, via find_top_k_diverse_frames) using VGGT's own depth+pose, and
penalizes disagreement with that partner frame's own prediction over
covisible pixels. That targets genuine 3D-consistent object identity
(robust to large viewpoint change) -- a stronger, harder property than
plain smoothness. loss_temporal_consistency here instead pairs every frame
t with t-1 (ADJACENT, not diversity-selected): the actual observed failure
is frame-to-frame flicker in ordinary sequences, which an adjacent-frame
loss directly targets, whereas two frames that are already far apart in a
clip optimizing to agree doesn't obviously constrain frame t to resemble
frame t-1 specifically. Diversity-selected pairing (matching VidEoMT's
mvc_top_k mechanism) is a plausible later extension if long-range/
viewpoint-robustness problems remain after fixing local flicker -- see the
temporal-consistency investigation in memory for that discussion.

Requires per-frame depth + camera extrinsics/intrinsics, which VGGT-Omega's
released checkpoint can produce via its (previously unused) CameraHead/
DenseHead -- see query_tracker.py's module docstring ("OPTIONAL DEPTH/
POSE") for how QueryTracker(compute_geometry=True) now supplies these.
Geometry (warp coordinates, covisibility mask) is computed under
torch.no_grad() -- only the mask logits themselves need gradient, matching
VidEoMT's own convention (the warped SOURCE mask is `.detach()`ed; only the
DESTINATION frame's own prediction is compared against it and receives
gradient, so a query's frame-t prediction is pulled toward consistency with
frame t-1's ALREADY-FIXED prediction, not the other way around -- this
avoids two frames' predictions collapsing toward each other by both moving,
which could otherwise reach a trivial "same wrong answer" optimum).
"""

import torch
import torch.nn.functional as F
from torch import nn

from query_tracker.config import CONFIG
from query_tracker.point_sampling import (
    calculate_uncertainty,
    get_uncertain_point_coords_with_randomness,
    point_sample,
)


def _compute_relative_transform(
    R_t: torch.Tensor, T_t: torch.Tensor, R_tp: torch.Tensor, T_tp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform mapping a 3D point in frame-t camera space to frame-t'
    camera space: X_tp = R_rel @ X_t + T_rel, R_rel = R_tp @ R_t^-1 (=
    R_tp @ R_t^T for a rotation). Ported from VidEoMT's criterion_videomt.py
    (same function, same math) -- see module docstring, "TEMPORAL
    CONSISTENCY"."""
    R_rel = R_tp @ R_t.transpose(-1, -2)
    T_rel = T_tp - R_rel @ T_t
    return R_rel, T_rel


def _pixel_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """(H, W, 3) homogeneous pixel coords (u=col, v=row, 1) at integer pixel centers."""
    rows = torch.arange(height, device=device, dtype=dtype)
    cols = torch.arange(width, device=device, dtype=dtype)
    grid_v, grid_u = torch.meshgrid(rows, cols, indexing="ij")
    return torch.stack([grid_u, grid_v, torch.ones_like(grid_u)], dim=-1)


def _unproject(depth: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Per-pixel 3D points in camera space. depth: (H, W). intrinsics: (3, 3).
    Returns (H, W, 3)."""
    height, width = depth.shape
    grid = _pixel_grid(height, width, depth.device, depth.dtype)  # (H, W, 3)
    rays = grid @ torch.inverse(intrinsics).transpose(-1, -2)  # (H, W, 3), K^-1 [u, v, 1]
    return rays * depth.unsqueeze(-1)


def _build_correspondence_field(
    depth_dst: torch.Tensor,
    intrinsics_src: torch.Tensor,
    intrinsics_dst: torch.Tensor,
    R_rel: torch.Tensor,
    T_rel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-warp field: for every DESTINATION pixel, the SOURCE pixel it
    samples from. Unprojects the destination frame with its own depth, maps
    those 3D points into the source camera (R_rel/T_rel map dst-cam ->
    src-cam), reprojects with intrinsics_src -- this is what F.grid_sample
    needs to produce output laid out on the destination pixel lattice.
    Ported from VidEoMT's criterion_videomt.py's build_correspondence_field.

    Returns:
        grid: (1, H, W, 2) normalized [-1, 1] sample coords into the source
            map (align_corners=False convention).
        z_proj: (H, W) depth of each point in the source camera (for the
            depth-agreement covisibility test).
    """
    height, width = depth_dst.shape
    points_dst = _unproject(depth_dst, intrinsics_dst)  # (H, W, 3) in dst cam
    points_src = points_dst @ R_rel.transpose(-1, -2) + T_rel  # (H, W, 3) in src cam
    z_proj = points_src[..., 2]
    proj = points_src @ intrinsics_src.transpose(-1, -2)  # (H, W, 3)
    z = proj[..., 2].clamp(min=1e-6)
    u = proj[..., 0] / z
    v = proj[..., 1] / z
    grid_x = 2.0 * (u + 0.5) / width - 1.0
    grid_y = 2.0 * (v + 0.5) / height - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1, H, W, 2)
    return grid, z_proj


def _compute_covisibility_mask(
    grid: torch.Tensor,
    z_proj: torch.Tensor,
    depth_src: torch.Tensor,
    depth_thresh: float,
) -> torch.Tensor:
    """Boolean (H, W) mask of destination pixels that are geometrically
    consistent with the source: in-bounds, in front of the camera, and
    within `depth_thresh` relative depth agreement between the reprojected
    depth (z_proj) and the source depth sampled at the correspondence.
    Ported from VidEoMT's criterion_videomt.py's compute_covisibility_mask
    (confidence-thresholding branch dropped -- this repo's DenseHead
    outputs depth_conf too, but the base geometric covisibility test alone
    is a reasonable starting filter without adding another tunable)."""
    grid_x, grid_y = grid[0, ..., 0], grid[0, ..., 1]
    covisible = (grid_x >= -1) & (grid_x <= 1) & (grid_y >= -1) & (grid_y <= 1) & (z_proj > 0)

    depth_src_sampled = F.grid_sample(
        depth_src[None, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False,
    )[0, 0]  # (H, W)
    return covisible & ((z_proj - depth_src_sampled).abs() < depth_thresh * z_proj.clamp(min=1e-6))


def _warp_mask_prob(mask_logits_src: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Sample the source soft mask (sigmoid probability) at the
    correspondence grid. Returns a DETACHED pseudo-target -- see module
    docstring, "TEMPORAL CONSISTENCY", for why only the destination frame's
    own prediction receives gradient."""
    prob = mask_logits_src.sigmoid()
    warped = F.grid_sample(prob, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return warped.detach()


def default_weight_dict(num_aux_layers: int = 0) -> dict[str, float]:
    """num_aux_layers: len(outputs["aux_outputs"]) this criterion will see
    (0 when mask annealing is disabled/fully decayed, since QueryHead then
    returns no aux_outputs at all -- see query_head.py). Aux layers use
    CONFIG.criterion.aux_loss_weight for every loss term, per Mask2Former/
    EoMT convention (a single shared weight for all intermediate layers,
    typically equal to the final layer's own weight)."""
    weights = {
        "loss_mask": CONFIG.criterion.loss_mask_weight,
        "loss_dice": CONFIG.criterion.loss_dice_weight,
        "loss_empty_mask": CONFIG.criterion.loss_empty_mask_weight,
        "loss_empty_mask_peak": CONFIG.criterion.loss_empty_mask_peak_weight,
        "loss_class": CONFIG.criterion.loss_class_weight,
        # Final-layer only, deliberately NOT included in the aux-layer loop
        # below -- see loss_temporal_consistency's docstring/module
        # docstring "TEMPORAL CONSISTENCY". Enforcing frame-to-frame
        # consistency on annealing-intermediate (not-yet-converged) L2
        # block predictions doesn't have a clear rationale, and VidEoMT's
        # own loss_multiview_consistency is likewise computed only once,
        # outside its aux-layer deep-supervision loop.
        "loss_temporal_consistency": CONFIG.criterion.loss_temporal_consistency_weight,
    }
    for i in range(num_aux_layers):
        for name in ("loss_mask", "loss_dice", "loss_empty_mask", "loss_empty_mask_peak", "loss_class"):
            weights[f"{name}_aux_{i}"] = CONFIG.criterion.aux_loss_weight
    return weights


def downsample_masks(masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """masks: (N, T, H, W) -> (N, T, size[0], size[1]), nearest-neighbor
    (preserves binary mask values, unlike bilinear/bicubic)."""
    num_gts, num_frames = masks.shape[:2]
    if num_gts == 0:
        return masks.new_zeros((0, num_frames, *size))
    flat = masks.reshape(num_gts * num_frames, 1, *masks.shape[-2:]).float()
    resized = F.interpolate(flat, size=size, mode="nearest")
    return resized.reshape(num_gts, num_frames, *size)


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float) -> torch.Tensor:
    """inputs, targets: (N, P). Returns a scalar."""
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float) -> torch.Tensor:
    """inputs, targets: (N, P). Returns a scalar."""
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / num_masks


def top_k_peak_ce_loss(
    inputs: torch.Tensor,
    k_min: int,
    num_masks: float,
    mask_threshold: float = CONFIG.eval.mask_threshold,
    k_fraction: float = CONFIG.criterion.empty_mask_peak_k_fraction,
) -> torch.Tensor:
    """inputs: (N, P) logits. For each of the N rows, computes the PER-PIXEL
    BCE-against-all-zero loss first, THEN averages only the top-`k` highest
    such per-pixel losses (equivalently: the k highest logits, since
    per-pixel BCE toward 0 is monotonic in the logit -- softplus(logit)).
    Directly penalizes a small, sharp, confidently-foreground region
    surviving within an otherwise background prediction -- see module
    docstring's "MEAN-BCE ALONE WASN'T ENOUGH" section for why
    sigmoid_ce_loss's whole-mask mean can't catch this (a small confident
    blob is invisible to a mean dominated by many correct background
    pixels).

    IMPORTANT: this averages the top-k PER-PIXEL LOSSES, not the top-k raw
    logits followed by a single BCE on their mean -- the latter is WRONG:
    mean(logits) of e.g. 20 pixels at +10 and 30 at -10 (k=50) is -2.0, which
    understates the blob's severity enormously, because averaging logits
    before the sigmoid nonlinearity lets confidently-wrong and confidently-
    right pixels cancel in logit space in a way that doesn't correspond to
    how confident/wrong the predictions actually are.

    PER-ROW k, SCALED BY EACH QUERY'S OWN BLOB SIZE -- see module docstring's
    "FIXED K WASN'T ENOUGH EITHER" section. A single fixed k (the original
    implementation) only penalizes a query's k worst pixels no matter how
    large its confident region actually is, so a big confident blob dilutes
    past a fixed k exactly like it dilutes past the whole-mask mean. Instead,
    each row i gets its own k_i = max(k_min, ceil(k_fraction *
    fg_pixel_count_i)), where fg_pixel_count_i is that row's count of pixels
    already above mask_threshold (in probability space -- the SAME
    population postprocess.py's mask_confidence_scores averages over at eval
    time, so the loss now targets a consistent fraction of whatever
    eval-time scoring actually looks at). fg_pixel_count_i is computed under
    torch.no_grad() -- it only decides how many pixels enter the topk, not
    something to backprop through.

    Implemented as a single vectorized sort (no Python-level per-row loop,
    since N can be ~200 * accumulation-window-size): rows are sorted
    descending by per-pixel loss once, then each row's own k_i determines how
    many of its (already-sorted) top entries count via a boolean column-index
    mask, avoiding torch.topk's single-scalar-k restriction.

    Returns a scalar, sum over rows / num_masks (same normalizer convention
    as sigmoid_ce_loss/dice_loss)."""
    num_rows, num_pixels = inputs.shape
    per_pixel_loss = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )  # (N, P)

    with torch.no_grad():
        fg_pixel_count = (inputs.sigmoid() > mask_threshold).sum(dim=1)  # (N,)
        k_per_row = torch.clamp(
            (k_fraction * fg_pixel_count.float()).ceil().long(), min=k_min, max=num_pixels
        )  # (N,)

    sorted_loss, _ = per_pixel_loss.sort(dim=1, descending=True)  # (N, P), worst pixels first
    column_idx = torch.arange(num_pixels, device=inputs.device).unsqueeze(0)  # (1, P)
    within_k = column_idx < k_per_row.unsqueeze(1)  # (N, P) bool

    row_sum = (sorted_loss * within_k).sum(dim=1)  # (N,)
    row_mean = row_sum / k_per_row.clamp(min=1).float()  # (N,)
    return row_mean.sum() / num_masks


class VideoSetCriterion(nn.Module):
    """Computes mask BCE + mask dice losses.

    Two steps:
        1) Hungarian assignment between GT tracks and query predictions (via matcher).
        2) Supervise each matched (query, track) pair's mask prediction over
           all T frames of the clip.
    """

    def __init__(
        self,
        matcher: nn.Module,
        weight_dict: dict[str, float] | None = None,
        losses: list[str] | None = None,
        num_points: int = CONFIG.criterion.num_points,
        oversample_ratio: float = CONFIG.criterion.oversample_ratio,
        importance_sample_ratio: float = CONFIG.criterion.importance_sample_ratio,
        num_aux_layers: int = 0,
        empty_mask_peak_k: int = CONFIG.criterion.empty_mask_peak_k,
        empty_mask_peak_k_fraction: float = CONFIG.criterion.empty_mask_peak_k_fraction,
    ) -> None:
        """
        Args:
            matcher: module computing a (pred_idx, gt_idx) assignment per clip
                (e.g. ConsistentHungarianMatcher).
            weight_dict: loss name -> relative weight (e.g. {"loss_mask": 1,
                "loss_dice": 1}). Defaults to `default_weight_dict(
                num_aux_layers)` (CONFIG.criterion.loss_*_weight plus
                CONFIG.criterion.aux_loss_weight for each of num_aux_layers
                aux layers).
            num_aux_layers: how many aux (intermediate L2 block) layers this
                criterion should expect/weight -- must match len(outputs[
                "aux_outputs"]) whenever mask annealing is enabled (i.e.
                l2_depth - 1; see query_head.py's run_l2_blocks). Only used
                to build the default weight_dict; ignored if weight_dict is
                passed explicitly.
            losses: subset of {"masks", "labels"} to compute. Defaults to
                CONFIG.criterion.losses (["masks", "labels"]).
            empty_mask_peak_k: MINIMUM number of highest-per-pixel-loss
                pixels averaged per unmatched query for loss_empty_mask_peak
                -- a floor, not the only pixels considered once a query's own
                confident region grows past this size (see
                top_k_peak_ce_loss/module docstring's "FIXED K WASN'T ENOUGH
                EITHER" section).
            empty_mask_peak_k_fraction: fraction of an unmatched query's OWN
                foreground pixel count (pixels already above
                CONFIG.eval.mask_threshold) that loss_empty_mask_peak
                penalizes, so a large confident blob gets proportionally more
                of its pixels covered by the peak loss, not just
                empty_mask_peak_k of them.
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict if weight_dict is not None else default_weight_dict(num_aux_layers)
        self.losses = losses if losses is not None else list(CONFIG.criterion.losses)

        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.empty_mask_peak_k = empty_mask_peak_k
        self.empty_mask_peak_k_fraction = empty_mask_peak_k_fraction

    def loss_masks(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Mask losses: point-sampled sigmoid BCE + dice for MATCHED queries
        (over all T frames of each matched (query, track) pair), plus two
        losses for UNMATCHED queries -- see module docstring's "EMPTY-MASK
        SUPERVISION" and "MEAN-BCE ALONE WASN'T ENOUGH" sections for why
        unmatched queries need explicit loss terms, and why one term alone
        (whole-mask mean BCE) wasn't sufficient:

        - loss_empty_mask: plain (not point-sampled) BCE toward an all-zero
          target over EVERY pixel. Not point-sampled: point sampling
          concentrates supervision on uncertain/boundary pixels of an
          ambiguous real object -- there is no such boundary for an all-zero
          target (every pixel has the same, unambiguous target), so a plain
          full-mask BCE is both simpler and correct here. Not paired with a
          dice loss: dice's numerator/denominator both degenerate toward the
          same trivial solution for an all-zero target (see dice_loss), so
          only BCE is used.
        - loss_empty_mask_peak: BCE toward zero on the mean of each
          unmatched query's top-k highest-probability pixels (see
          top_k_peak_ce_loss) -- catches a small, sharp, confidently-
          foreground region that loss_empty_mask's whole-mask mean can miss
          entirely (the many correct background pixels dominate that mean).

        targets[i]["masks"]: (num_gts, T, H, W), already at mask_logits'
        resolution (VideoSetCriterion.forward downsamples once and passes
        the same downsampled targets to both the matcher and this method).
        """
        assert "mask_logits" in outputs
        src_masks_all = outputs["mask_logits"]  # (B, T, Q, H, W)
        num_queries = src_masks_all.shape[2]

        src_masks_list = []
        target_masks_list = []
        empty_src_masks_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=src_masks_all.device)
            if pred_idx.numel() > 0:
                unmatched_mask[pred_idx] = False
                # (num_matched, T, H, W)
                src_masks_list.append(src_masks_all[b, :, pred_idx].transpose(0, 1))
                target_masks_list.append(targets[b]["masks"][gt_idx].to(src_masks_all))
            # (num_unmatched, T, H, W)
            empty_src_masks_list.append(src_masks_all[b, :, unmatched_mask].transpose(0, 1))

        empty_src_masks = torch.cat(empty_src_masks_list, dim=0)  # (N_empty, T, H, W)
        empty_flat = empty_src_masks.flatten(1)  # (N_empty, T*H*W) -- top-k considers the whole clip
        empty_target = torch.zeros_like(empty_flat)
        loss_empty_mask = sigmoid_ce_loss(empty_flat, empty_target, num_empty_masks)
        loss_empty_mask_peak = top_k_peak_ce_loss(
            empty_flat, self.empty_mask_peak_k, num_empty_masks, k_fraction=self.empty_mask_peak_k_fraction,
        )

        if not src_masks_list:
            zero = src_masks_all.sum() * 0.0
            return {
                "loss_mask": zero,
                "loss_dice": zero,
                "loss_empty_mask": loss_empty_mask,
                "loss_empty_mask_peak": loss_empty_mask_peak,
            }

        src_masks = torch.cat(src_masks_list, dim=0)  # (N, T, H, W)
        target_masks = torch.cat(target_masks_list, dim=0)  # (N, T, H, W)

        src_masks = src_masks.flatten(0, 1)[:, None]  # (N*T, 1, H, W)
        target_masks = target_masks.flatten(0, 1)[:, None]  # (N*T, 1, H, W)

        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks.to(torch.float32),
                calculate_uncertainty,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            point_labels = point_sample(target_masks, point_coords.to(target_masks), align_corners=False).squeeze(1)

        point_logits = point_sample(src_masks, point_coords.to(src_masks), align_corners=False).squeeze(1)

        return {
            "loss_mask": sigmoid_ce_loss(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss(point_logits, point_labels, num_masks),
            "loss_empty_mask": loss_empty_mask,
            "loss_empty_mask_peak": loss_empty_mask_peak,
        }

    def loss_labels(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Binary classification loss for QueryHead.class_head -- see module
        docstring's "CLASSIFIER, TAKE TWO". Every UNMATCHED query is
        supervised toward target=0 (no object). MATCHED queries are
        supervised with FRAME-AWARE targets from the matched GT track's own
        masks at this resolution: target=1 on frames where that GT track is
        present (any foreground pixel), target=0 on frames where it is absent.
        This avoids teaching "always object" on temporally absent frames just
        because the query is clip-matched.

        class_eos_coef down-weights the (vastly more numerous) unmatched/
        no-object targets' contribution, mirroring VidEoMT's own eos_coef --
        see CriterionConfig.class_eos_coef's docstring for why this is safe
        to use again even though it alone didn't save the ORIGINAL
        (differently-scoped) class_head.

        num_masks: not used here -- included for a uniform get_loss/get_loss
        call signature across all loss_* methods, and because
        num_matched-normalized quantities elsewhere in this class use the
        same name. Matched-query terms are normalized by num_masks, unmatched
        by num_empty_masks -- both are the SAME window-wide totals loss_masks
        uses, so loss_class's magnitude stays comparable across accumulation
        windows the same way loss_mask/loss_empty_mask already do.
        """
        assert "class_logits" in outputs
        src_logits_all = outputs["class_logits"]  # (B, T, Q)
        num_queries = src_logits_all.shape[2]

        matched_logits_list = []
        matched_targets_list = []
        empty_logits_list = []
        for b, (pred_idx, gt_idx) in enumerate(indices):
            unmatched_mask = torch.ones(num_queries, dtype=torch.bool, device=src_logits_all.device)
            if pred_idx.numel() > 0:
                unmatched_mask[pred_idx] = False
                matched_logits_list.append(src_logits_all[b, :, pred_idx].transpose(0, 1))  # (num_matched, T)
                matched_target = targets[b]["masks"][gt_idx].reshape(gt_idx.numel(), src_logits_all.shape[1], -1).any(dim=-1)
                matched_targets_list.append(matched_target.to(src_logits_all.dtype))
            empty_logits_list.append(src_logits_all[b, :, unmatched_mask].transpose(0, 1))  # (num_unmatched, T)

        # Mirror sigmoid_ce_loss's convention (mean over each query's own T
        # frames FIRST, then sum over queries, then divide by a normalizer
        # that counts QUERIES) -- NOT flatten-then-sum-then-divide-by-query-
        # count, which double-counts every unmatched/matched query T times
        # relative to num_empty_masks/num_masks (both of which count queries,
        # not query-frames -- see num_empty_masks_for). Caught via a real
        # training run showing frac_above_keep_threshold pinned at 1.0000 for
        # unmatched queries despite a nonzero loss_class -- the inflated
        # (T=5x too large) empty-query loss combined with class_eos_coef=0.1
        # left barely any effective gradient reaching the classifier's
        # no-object direction.
        empty_logits = torch.cat(empty_logits_list, dim=0)  # (N_empty, T)
        empty_target = torch.zeros_like(empty_logits)
        empty_loss = F.binary_cross_entropy_with_logits(empty_logits, empty_target, reduction="none")
        loss_class_empty = CONFIG.criterion.class_eos_coef * empty_loss.mean(dim=1).sum() / num_empty_masks

        if not matched_logits_list:
            return {"loss_class": loss_class_empty}

        matched_logits = torch.cat(matched_logits_list, dim=0)  # (N_matched, T)
        matched_target = torch.cat(matched_targets_list, dim=0)  # (N_matched, T), frame-aware 0/1
        matched_loss = F.binary_cross_entropy_with_logits(matched_logits, matched_target, reduction="none")
        loss_class_matched = matched_loss.mean(dim=1).sum() / num_masks

        return {"loss_class": loss_class_matched + loss_class_empty}

    def loss_temporal_consistency(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple[torch.Tensor, torch.Tensor]],
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        """Adjacent-frame (t vs t-1) geometric mask-warp consistency for
        MATCHED queries only -- see module docstring, "TEMPORAL
        CONSISTENCY". Requires targets[b] to carry "depth" ((T, H_d, W_d)),
        "extrinsics" ((T, 3, 4), [R | T] camera-from-world), and
        "intrinsics" ((T, 3, 3)) -- see query_tracker.py's
        QueryTracker(compute_geometry=True) and train.py for how these get
        attached. Silently contributes zero loss (with a warning-free early
        return) for any clip missing these keys, so this loss can be added
        to CONFIG.criterion.losses without also requiring EVERY training
        run to pay for depth/pose computation -- callers that don't pass
        compute_geometry=True simply never populate these keys, and this
        loss becomes a no-op rather than an error.

        num_empty_masks: unused (temporal consistency has no unmatched-query
        term -- an unmatched query has no real object identity to be
        consistent about) -- accepted for a uniform get_loss signature.
        """
        assert "mask_logits" in outputs
        src_masks_all = outputs["mask_logits"]  # (B, T, Q, H, W)
        mask_h, mask_w = src_masks_all.shape[-2:]
        depth_thresh = CONFIG.criterion.temporal_depth_thresh
        min_covis_pixels = CONFIG.criterion.temporal_min_covis_pixels

        loss_sum = src_masks_all.sum() * 0.0
        weight_sum = src_masks_all.new_zeros(())

        for b, (pred_idx, gt_idx) in enumerate(indices):
            if pred_idx.numel() == 0:
                continue
            target = targets[b]
            if "depth" not in target or "extrinsics" not in target or "intrinsics" not in target:
                continue

            num_frames = src_masks_all.shape[1]
            depth = F.interpolate(
                target["depth"].to(src_masks_all).reshape(num_frames, 1, *target["depth"].shape[-2:]),
                size=(mask_h, mask_w), mode="bilinear", align_corners=False,
            ).squeeze(1)  # (T, H, W), resized to the mask grid
            extrinsics = target["extrinsics"].to(src_masks_all)  # (T, 3, 4)
            intrinsics = target["intrinsics"].to(src_masks_all).clone()  # (T, 3, 3)
            # intrinsics were built for the ORIGINAL depth resolution;
            # rescale the focal lengths/principal point to match the
            # resized depth grid above so _unproject/_build_correspondence_field
            # stay geometrically correct at (mask_h, mask_w).
            src_h, src_w = target["depth"].shape[-2:]
            intrinsics[:, 0, 0] *= mask_w / src_w
            intrinsics[:, 0, 2] *= mask_w / src_w
            intrinsics[:, 1, 1] *= mask_h / src_h
            intrinsics[:, 1, 2] *= mask_h / src_h

            matched_masks = src_masks_all[b, :, pred_idx]  # (T, num_matched, H, W)

            with torch.no_grad():
                R = extrinsics[:, :, :3]
                T = extrinsics[:, :, 3]

            for t in range(1, num_frames):
                with torch.no_grad():
                    R_rel, T_rel = _compute_relative_transform(R[t - 1], T[t - 1], R[t], T[t])
                    grid, z_proj = _build_correspondence_field(
                        depth[t], intrinsics[t - 1], intrinsics[t], R_rel, T_rel,
                    )
                    covis = _compute_covisibility_mask(grid, z_proj, depth[t - 1], depth_thresh)
                    n_covis = covis.sum()
                if n_covis < min_covis_pixels:
                    continue
                covis_f = covis.float()

                src_logits = matched_masks[t - 1].unsqueeze(1)  # (num_matched, 1, H, W)
                dst_logits = matched_masks[t].unsqueeze(1)  # (num_matched, 1, H, W)
                grid_expanded = grid.expand(src_logits.shape[0], -1, -1, -1)
                warped_prob = _warp_mask_prob(src_logits, grid_expanded)[:, 0]  # (num_matched, H, W)

                per_pixel_loss = F.binary_cross_entropy_with_logits(
                    dst_logits[:, 0], warped_prob, reduction="none",
                )  # (num_matched, H, W)
                per_query_loss = (per_pixel_loss * covis_f).sum(dim=(-2, -1)) / n_covis.clamp(min=1)

                with torch.no_grad():
                    src_area = src_logits[:, 0].sigmoid().sum(dim=(-2, -1)).clamp(min=1.0)
                    per_query_weight = n_covis.float() / src_area

                loss_sum = loss_sum + (per_query_weight * per_query_loss).sum()
                weight_sum = weight_sum + per_query_weight.sum()

        if float(weight_sum) == 0.0:
            return {"loss_temporal_consistency": loss_sum}
        return {"loss_temporal_consistency": loss_sum / weight_sum.clamp(min=1e-6)}

    def get_loss(
        self,
        loss: str,
        outputs: dict,
        targets: list[dict],
        indices: list,
        num_masks: float,
        num_empty_masks: float,
    ) -> dict[str, torch.Tensor]:
        if loss == "masks":
            return self.loss_masks(outputs, targets, indices, num_masks, num_empty_masks)
        if loss == "labels":
            return self.loss_labels(outputs, targets, indices, num_masks, num_empty_masks)
        if loss == "temporal":
            return self.loss_temporal_consistency(outputs, targets, indices, num_masks, num_empty_masks)
        raise AssertionError(f"do you really want to compute {loss} loss?")

    def num_empty_masks_for(self, num_queries: int, targets: list[dict]) -> float:
        """sum(num_queries - min(num_queries, num_gts)) over `targets` --
        the total unmatched-query count `loss_masks` will normalize
        loss_empty_mask by, computable with NO model forward pass (depends
        only on num_queries and each clip's GT track count, not on which
        queries end up matched or on any prediction content -- the matcher
        always matches min(num_queries, num_gts) queries in a clip, one per
        GT track, see consistent_matcher.py). Exposed so callers doing
        gradient accumulation (see query_tracker/train.py) can compute one
        window-wide total across several clips before any forward pass, the
        same way num_masks is computed.
        """
        total = 0.0
        for t in targets:
            num_matched = min(num_queries, len(t["masks"]))
            total += num_queries - num_matched
        return total

    def forward(
        self,
        outputs: dict,
        targets: list[dict],
        num_masks: float | None = None,
        num_empty_masks: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            outputs: dict with "mask_logits" (B, T, Q, H, W), and optionally
                "aux_outputs" (list of dicts, same key, one per L2 block
                excluding the final one -- see module docstring for how
                these are supervised).
            targets: list of length B, each a dict with "masks" (num_gts, T,
                H_full, W_full) at the dataloader's full image resolution --
                downsampled here (once) to mask_logits' (H, W) before being
                passed to the matcher and the loss functions, so both
                operate on identical targets.
            num_masks: loss_mask/loss_dice normalizer. Defaults to this
                call's own sum(len(t["masks"])) (correct for a real batch of
                B>1 clips in one call).
            num_empty_masks: loss_empty_mask normalizer (see
                num_empty_masks_for). Defaults to this call's own total.

            Callers doing gradient accumulation over several separate
            per-clip forward/backward calls MUST pass BOTH normalizers
            explicitly, computed once over the whole accumulation window --
            see query_tracker/train.py's two-pass accumulation loop. Passing
            neither (the default) silently produces the wrong gradient under
            accumulation, because each call's local normalizer differs from
            the window-wide total whenever GT track counts vary across
            clips in the window.

        Returns:
            dict of loss name -> scalar tensor (loss_mask/loss_dice/
            loss_empty_mask/loss_empty_mask_peak/loss_class). If
            outputs["aux_outputs"] is present and non-empty, also includes
            "loss_mask_aux_i"/"loss_dice_aux_i"/"loss_empty_mask_aux_i"/
            "loss_empty_mask_peak_aux_i"/"loss_class_aux_i" for each aux
            layer i (0 == earliest L2 block), each already included in
            weight_dict lookup the same way as the final-layer losses (see
            default_weight_dict/CONFIG.criterion.aux_loss_weight).
        """
        mask_h, mask_w = outputs["mask_logits"].shape[-2:]
        num_queries = outputs["mask_logits"].shape[2]
        # "masks" is downsampled to mask_logits' resolution here (once, see
        # docstring); depth/extrinsics/intrinsics (see
        # loss_temporal_consistency) are copied through UNCHANGED -- they're
        # resized to the mask grid inside that loss itself (intrinsics need
        # rescaling alongside the resize, which downsample_masks' plain
        # nearest-neighbor resize doesn't do), so they must survive this
        # rebuild rather than being dropped like every other stray key on
        # the original targets dicts.
        targets = [
            {
                "masks": downsample_masks(t["masks"], (mask_h, mask_w)),
                **{k: t[k] for k in ("depth", "extrinsics", "intrinsics") if k in t},
            }
            for t in targets
        ]

        indices = self.matcher(outputs, targets)

        if num_masks is None:
            num_masks = sum(len(t["masks"]) for t in targets)
        num_masks = max(num_masks, 1)

        if num_empty_masks is None:
            num_empty_masks = self.num_empty_masks_for(num_queries, targets)
        num_empty_masks = max(num_empty_masks, 1)

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks, num_empty_masks))

        # Deep supervision: same matcher indices as the final layer (see
        # module docstring for why aux layers are not re-matched), same
        # normalizers (already window-wide totals independent of which
        # layer's predictions are being scored). "temporal" is deliberately
        # EXCLUDED here -- see default_weight_dict's comment on why
        # loss_temporal_consistency is final-layer-only.
        aux_losses_to_compute = [loss for loss in self.losses if loss != "temporal"]
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            for loss in aux_losses_to_compute:
                aux_losses = self.get_loss(loss, aux, targets, indices, num_masks, num_empty_masks)
                losses.update({f"{k}_aux_{i}": v for k, v in aux_losses.items()})

        return losses

    def __repr__(self, _repr_indent: int = 4) -> str:
        head = "Criterion " + self.__class__.__name__
        body = [
            f"matcher: {self.matcher.__repr__()}",
            f"losses: {self.losses}",
            f"weight_dict: {self.weight_dict}",
            f"num_points: {self.num_points}",
            f"oversample_ratio: {self.oversample_ratio}",
            f"importance_sample_ratio: {self.importance_sample_ratio}",
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)

