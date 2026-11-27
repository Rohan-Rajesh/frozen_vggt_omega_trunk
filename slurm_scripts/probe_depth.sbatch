#!/bin/bash
#SBATCH --job-name=depth-probe
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_depth_%j.out
#SBATCH --error=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/probe_depth_%j.err

# Does 3D depth STRUCTURE predict the judge's verdict?
# See query_tracker/utils/probe_depth_structure.py for the full rationale.
#
# The --constraint line is not optional: the ckpt partition includes P100
# nodes (sm_60), and this env's PyTorch ships kernels for sm_75+ only, so a
# P100 fails at the first CUDA launch with "no kernel image is available".
# Measured directly on this cluster.
#
# This is a PROBE, not a cache build: ~150 videos, one pass, no outputs
# written except the log. Nothing downstream depends on it finishing, so a
# preemption just means resubmitting.

set -uo pipefail

REPO=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
TEMP="${REPO}/temp"

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd "${REPO}"
mkdir -p "${TEMP}"

ROOT_PATH=/gscratch/scrubbed/rohanr12/nymeria_blender/train
VGGT_CKPT="${REPO}/vggt_omega_1b_512.pt"
PHASE1B_CKPT="${REPO}/query_tracker_out_phase1b/query_tracker_step10000.pt"
LIMIT_VIDEOS=${LIMIT_VIDEOS:-150}

for f in "${VGGT_CKPT}" "${PHASE1B_CKPT}" "${ROOT_PATH}/annotations.json"; do
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing required input: ${f}" >&2
        exit 1
    fi
done

echo "[$(date)] starting on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

RESULT="${TEMP}/probe_depth_result_${SLURM_JOB_ID:-local}.txt"

python -m query_tracker.utils.probe_depth_structure \
    --root-path "${ROOT_PATH}" \
    --vggt-checkpoint-path "${VGGT_CKPT}" \
    --query-tracker-checkpoint "${PHASE1B_CKPT}" \
    --limit-videos "${LIMIT_VIDEOS}" \
    2>&1 | tee "${RESULT}"

status=${PIPESTATUS[0]}
echo "[$(date)] exit ${status}; result -> ${RESULT}"
exit "${status}"

