#!/bin/bash
#SBATCH --job-name=probe-gt-full
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100|h200|rtx6k"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_gt_full_%j.out
#SBATCH --error=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_gt_full_%j.err

# GT boxes + ALL THREE FEATURE BLOCKS (dim 81). The companion to
# probe_gt_boxes.sbatch, which is the same run at dim 33 (geometry only).
#
# THE ONE QUESTION THIS ANSWERS: do the aggregator-derived blocks
# (appearance, depth-conf) carry signal that box trajectory shape does not,
# WHEN THE BOXES ARE GOOD? Nothing measured so far can tell you, and the
# answer decides two things: what goes in the cache, and whether VGGT is
# load-bearing for phase 2 at all.
#
# WHAT IS ALREADY KNOWN (read before interpreting this run):
#
#   GT boxes,         dim 33:  rho +0.339  AUROC 0.719  R^2 +0.116  (+0.088 vs floor)
#   discovered boxes, dim 81:  rho +0.254  AUROC 0.634  R^2 +0.039  (+0.003 vs floor)
#
# Note what that pair does NOT establish. The two runs differ in BOTH box
# source and feature set, so the comparison is confounded -- it just happens
# to be confounded in the direction that strengthens the reading, since the
# run with MORE features did WORSE. This run removes the confound by holding
# boxes fixed at GT and varying only the feature set against the dim-33 run.
#
# HOW TO READ IT, against GT dim 33 (rho +0.339 / AUROC 0.719):
#
#   clearly ABOVE   -> the aggregator contributes beyond trajectory shape.
#                      Keep both blocks in the cache; VGGT is load-bearing;
#                      swapping in an off-the-shelf segmentation backbone
#                      would cost you this margin.
#   roughly LEVEL   -> phase 2 is a trajectory model and the aggregator is
#                      functioning as an expensive box detector. Build the
#                      cache geometry-only (much smaller, much faster, and a
#                      smaller head), and a better box/mask source becomes
#                      the obvious lever.
#   clearly BELOW   -> 48 extra dims are diluting a 33-dim signal at this
#                      sample size, which is a ridge-capacity artifact and
#                      NOT evidence the blocks are useless. Re-read with a
#                      larger --alpha before concluding anything.
#
# "Clearly" means outside the null band the run prints. At n_val ~ 390 that
# band is near +/-0.18, so a rho difference under ~0.05 is not a difference.
# Compare rho and AUROC, not R^2: R^2 is the noisiest of the three here.
#
# WHY THIS NEEDS A GPU WHEN probe_gt_boxes.sbatch DID NOT: that run passed
# --no-appearance --no-depth-conf, so needs_model was false and nothing but
# RLE decoding happened. Turning either block on constructs the 1B
# aggregator and runs real forwards. GT mode skips INFERENCE (no windowed
# detection pass, no matching), but appearance still re-runs the aggregator
# per subsampled frame and depth-conf still runs aggregator + DenseHead, so
# expect runtime in the same class as the discovered-track run -- that one
# took ~8.25 min/video on an rtx6k. Hence 12h and the shard file.
#
# SEPARATE SHARD FROM THE DISCOVERED RUN. probe_aggregator.sbatch writes
# probe_shard.jsonl. Sharing it would silently mix GT and discovered
# features into one design matrix and the resume would treat a video done
# under one mode as done under the other. The name below is distinct on
# purpose. Delete it to force a clean run.
#
# CONSTRAINT: p100 (sm_60) is the one GPU to avoid -- this env's PyTorch
# ships sm_75+ kernels only. Everything in the list works. 2080ti (11GB) is
# excluded: measured peak on the discovered run was ~9.1 GiB, which is too
# close to the edge to risk a 12h job on.

set -uo pipefail

readonly repo=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
readonly temp="${repo}/temp"

# --- edit these ------------------------------------------------------
readonly joined_jsonl=/gscratch/krishna/aagate/synth-bench-work/label_study/train_pipeline_joined_geom.jsonl
readonly dataset_root=/gscratch/krishna/aagate/synth-bench-split/train/pipeline_batches
readonly vggt_ckpt="${repo}/weights/vggt_omega_1b_512.pt"
readonly phase1b_ckpt="${repo}/query_tracker_out_phase1b/query_tracker_step8000.pt"
readonly limit_videos=400       # same 400 as the dim-33 GT run, same --seed
readonly min_geom_box_iou=0     # must match the dim-33 run or the row sets differ
readonly threshold=0.5
readonly appearance_seed=0      # MUST match the cache's --appearance-seed
# ---------------------------------------------------------------------

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd "${repo}"
mkdir -p "${temp}"

# The checkpoints are genuinely LOADED on this path, unlike the dim-33 GT
# run where they only had to exist.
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

readonly feats="${temp}/probe_gt_full_feats_${SLURM_JOB_ID:-local}.npz"
readonly shard="${temp}/probe_gt_full_shard.jsonl"
readonly result="${temp}/probe_gt_full_result_${SLURM_JOB_ID:-local}.txt"

echo "[$(date)] starting on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

if [[ -f "${shard}" ]]; then
    echo "  resuming: $(wc -l < "${shard}") video(s) already in ${shard}"
else
    echo "  no shard yet -- starting from video 1"
fi

python -u -m query_tracker.utils.probe_aggregator_regression --joined-jsonl "${joined_jsonl}" --dataset-root "${dataset_root}" --vggt-checkpoint-path "${vggt_ckpt}" --query-tracker-checkpoint "${phase1b_ckpt}" --use-gt-boxes --with-appearance --with-depth-conf --appearance-seed "${appearance_seed}" --limit-videos "${limit_videos}" --min-geom-box-iou "${min_geom_box_iou}" --threshold "${threshold}" --shard-file "${shard}" --resume --save-features "${feats}" 2>&1 | tee "${result}"

status=${PIPESTATUS[0]}

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true

echo "[$(date)] exit ${status}"
echo "  log      ${result}"
[[ -f "${feats}" ]] && echo "  features ${feats}"
[[ -f "${shard}" ]] && echo "  shard    ${shard} ($(wc -l < "${shard}") videos)"
echo
echo "COMPARE AGAINST: GT dim 33 -> rho +0.339 / AUROC 0.719 / R^2 +0.116"
exit "${status}"

