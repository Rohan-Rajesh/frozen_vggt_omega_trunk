#!/bin/bash
#SBATCH --job-name=probe-agg
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100|h200|rtx6k"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_agg_%j.out
#SBATCH --error=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_agg_%j.err

# Does the REAL feature path beat the pipeline's six scalars at predicting
# gt_surface_visibility_fraction? See probe_aggregator_regression.py for the
# full rationale. Short version: the scalars bound was 0.631, which for THIS
# label is a floor (not a ceiling) because observed surface fraction is
# genuinely determined by video content. This measures whether aggregator
# features clear it BEFORE committing to a full cache build.
#
# WHAT CHANGED AFTER THE FIRST REAL RUN (read before editing the knobs):
#
#   1. FEATURE BLOCKS. The first run measured box geometry ONLY (dim 33) and
#      reported 0.544 as the feature path's number. That is the exact
#      configuration track_class_head.py records as already insufficient:
#      geometry-only peaked at ~0.674 then DEGRADED while train AUROC
#      climbed. appearance + depth-conf are now ON BY DEFAULT here (dim 81),
#      so the probe measures what the cache would actually contain.
#   2. SAMPLE SIZE. 60 videos gave 117 tracks / 40 validation, where the
#      Spearman null band is +/-0.32 -- wide enough that a genuinely useful
#      weak signal reports as zero about half the time. The script now
#      measures and PRINTS that band by label permutation, and says
#      INCONCLUSIVE rather than claiming a negative when it cannot resolve.
#      400 videos puts the band near +/-0.11.
#   3. min_geom_box_iou 0.4 -> 0. At 0.4 the join filter cost 874 of 2863
#      labeled rows to buy ~96% vs ~93% match accuracy; at this sample size
#      the data is worth more than the cleaner join.
#
# Decision rule: read the VERDICT LINE, not the raw rho. "SIGNAL DETECTED"
# -> the features carry something; then compare AUROC to the 0.631 floor.
# "INCONCLUSIVE" -> raise limit_videos, the run proved nothing either way.
# "REAL NEGATIVE" -> the run had resolution and found nothing.
#
# RUNTIME: appearance is a SECOND inference pass -- one forward per
# subsampled frame per video, on top of the windowed pass. Expect roughly
# 2-3x the per-video cost of the geometry-only run, and 400 videos instead
# of 60. Hence 12h, not 3h. If it still times out, shard by splitting the
# video list (--limit-videos with a different --seed samples a different
# subset) or drop --with-appearance LAST, not first.
#
# CONSTRAINT: p100 (sm_60) is the one GPU to avoid -- this env's PyTorch
# ships sm_75+ kernels only, so a p100 dies at the first CUDA launch with
# "no kernel image is available". Measured on this cluster. Everything else
# on ckpt-all works: rtx6k (24GB, sm_75), a40/a100, l40/l40s, h200.
# rtx6k and h200 are in the list specifically because they are usually less
# contended than the a40/l40 pool, and a 1-GPU request often schedules
# sooner there. 2080ti is sm_75 and would also RUN, but it has only 11GB --
# left out until peak VRAM is measured. If a run shows headroom under ~9GB,
# add 2080ti here for a much larger node pool.
#
# READS FRAMES IN PLACE: --dataset-root walks the pipeline's own
# batch_*/output/step1_frames/<video>/ tree. Nothing is written except the
# log and --save-features, which matters because gpfs is at 99% and
# materializing a flat frames tree already failed with Errno 122.
#
# Preemption just means resubmitting: the probe writes no partial state and
# nothing downstream depends on it finishing.

# OUTPUT IS UNBUFFERED (-u) DELIBERATELY. stdout here is a pipe into tee,
# so without -u Python uses a ~4-8KB block buffer and the log shows NOTHING
# for hours -- while stderr (warnings) appears immediately, which makes a
# healthy job look hung. Measured: a 6.5h run whose log held only the
# banner and one warning.
#
# PREEMPTION COSTS THE WHOLE RUN unless --resume-from is used. ckpt-all
# preempted the first attempt after 8h15m (g3030 -> g3026) and it restarted
# from video 1. The probe now appends each video's features to a .jsonl as
# it goes and --resume-from skips videos already in it.

set -uo pipefail

readonly repo=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
readonly temp="${repo}/temp"

# --- edit these ------------------------------------------------------
readonly joined_jsonl=/gscratch/krishna/aagate/synth-bench-work/label_study/train_pipeline_joined_geom.jsonl
readonly dataset_root=/gscratch/krishna/aagate/synth-bench-split/train/pipeline_batches
readonly vggt_ckpt="${repo}/weights/vggt_omega_1b_512.pt"
readonly phase1b_ckpt="${repo}/query_tracker_out_phase1b/query_tracker_step8000.pt"
readonly limit_videos=400       # 60 was underpowered: null band +/-0.32
readonly min_geom_box_iou=0     # 0 keeps all rows (+874, at ~93% match acc)
readonly threshold=0.5          # binarization point for the comparable AUROC
readonly appearance_seed=0      # MUST match the cache's --appearance-seed
# ---------------------------------------------------------------------

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd "${repo}"
mkdir -p "${temp}"

for f in "${joined_jsonl}" "${vggt_ckpt}" "${phase1b_ckpt}"; do
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing required input: ${f}" >&2
        exit 1
    fi
done
if [[ ! -d "${dataset_root}" ]]; then
    echo "ERROR: dataset_root does not exist: ${dataset_root}" >&2
    exit 1
fi

echo "[$(date)] starting on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

readonly feats="${temp}/probe_feats_${SLURM_JOB_ID:-local}.npz"
# FIXED name, deliberately not keyed by job id: a requeue reuses the same
# job id (so that would work), but a manual resubmit gets a new one and
# would silently start from scratch. Delete this file to force a clean run.
readonly shard="${temp}/probe_shard.jsonl"
readonly result="${temp}/probe_agg_result_${SLURM_JOB_ID:-local}.txt"

if [[ -f "${shard}" ]]; then
    echo "  resuming: $(wc -l < "${shard}") video(s) already in ${shard}"
else
    echo "  no shard yet -- starting from video 1"
fi

python -u -m query_tracker.utils.probe_aggregator_regression --joined-jsonl "${joined_jsonl}" --dataset-root "${dataset_root}" --vggt-checkpoint-path "${vggt_ckpt}" --query-tracker-checkpoint "${phase1b_ckpt}" --limit-videos "${limit_videos}" --min-geom-box-iou "${min_geom_box_iou}" --threshold "${threshold}" --with-appearance --with-depth-conf --appearance-seed "${appearance_seed}" --shard-file "${shard}" --resume --save-features "${feats}" 2>&1 | tee "${result}"

status=${PIPESTATUS[0]}

# Peak VRAM decides whether 2080ti (11GB) can join the constraint above.
# NOTE: this run loads DenseHead as well as the aggregator and runs an extra
# forward pass, so it needs MORE than the geometry-only run did -- a 2080ti
# verdict from the earlier log does not carry over.
#
# MEMORY IS NOW BOUNDED BY depth_conf_chunk, NOT by max_frames. The first
# attempt OOMed trying to allocate 268 GiB: the depth pass ran all 64
# subsampled frames through the aggregator at once, and global attention is
# O(tokens^2) -- 64*1029 tokens in fp32. It is chunked at window_size (5)
# now, peaking near 1.6 GiB for that pass. If you raise depth_conf_chunk,
# memory grows QUADRATICALLY: 8 frames ~4 GiB, 16 frames ~16 GiB.
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true

echo "[$(date)] exit ${status}"
echo "  log      ${result}"
[[ -f "${feats}" ]] && echo "  features ${feats}"
[[ -f "${shard}" ]] && echo "  shard    ${shard} ($(wc -l < "${shard}") videos)"
exit "${status}"

