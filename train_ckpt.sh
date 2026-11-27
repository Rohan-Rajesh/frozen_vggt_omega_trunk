#!/bin/bash
#SBATCH --job-name=vggt-phase2
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=8:45:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=train_out/phase2_%j.out
#SBATCH --error=train_out/phase2_%j.err

# Auto-resuming phase 2 (track-class head on a frozen box branch).
#
# On ckpt, a preempted job is requeued and this script re-runs FROM THE TOP.
# A plain --finetune-checkpoint command would therefore restart training at
# step 0 every time it is preempted, silently discarding all progress. The
# dispatch below fixes that: the FIRST launch warm-starts from the phase-1b
# checkpoint, and every REQUEUED launch resumes from the newest checkpoint
# this run has already written.
#
# --freeze-box-branch MUST be passed on both paths. It is what selects phase 2
# at all (it switches the loss set to ["track_class"] and freezes the box
# branch); omitting it on resume would silently unfreeze everything and train
# the box branch at the phase-2 learning rate, corrupting the warm-started
# weights rather than failing loudly.

set -euo pipefail

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd /mmfs1/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
mkdir -p train_out

PHASE1B_CKPT=./query_tracker_out_phase1b/query_tracker_step8000.pt
OUTPUT_DIR=./query_tracker_out_phase2
ITERS=5000
LR=1e-4

# Newest checkpoint THIS run has written, by step number (not mtime -- a
# requeue can rewrite an older file's mtime). Empty on the first launch.
LATEST=$(ls -1 "${OUTPUT_DIR}"/query_tracker_step*.pt 2>/dev/null \
    | sed 's/.*query_tracker_step\([0-9]*\)\.pt/\1 &/' \
    | sort -n -k1,1 \
    | tail -1 \
    | cut -d' ' -f2- || true)

if [[ -n "${LATEST}" ]]; then
    echo "[$(date)] RESUMING from ${LATEST} (requeue/restart)"
    CKPT_ARGS=(--resume-checkpoint "${LATEST}")
else
    echo "[$(date)] FIRST LAUNCH: warm-starting from ${PHASE1B_CKPT}"
    if [[ ! -f "${PHASE1B_CKPT}" ]]; then
        echo "ERROR: phase-1b checkpoint not found: ${PHASE1B_CKPT}" >&2
        exit 1
    fi
    CKPT_ARGS=(--finetune-checkpoint "${PHASE1B_CKPT}")
fi

# --max-iters is passed alongside --finetune-iters so BOTH paths agree on the
# schedule length. In --finetune-checkpoint mode train() overrides max_iters
# with finetune_iters; on the --resume-checkpoint path that override does not
# happen, so without this the resumed run would build a scheduler sized to
# CONFIG.train.max_iters and then have the checkpoint's scheduler state
# loaded on top of it -- a mismatch that is easy to miss because it only
# shows up as a subtly wrong LR curve, not an error.
torchrun --nproc_per_node=1 -m query_tracker.train \
    "${CKPT_ARGS[@]}" \
    --freeze-box-branch \
    --finetune-iters "${ITERS}" \
    --max-iters "${ITERS}" \
    --finetune-lr "${LR}" \
    --output-dir "${OUTPUT_DIR}" \
    --checkpoint-every 250 \
    --eval-every 1000

