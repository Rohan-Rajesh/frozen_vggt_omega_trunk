#!/bin/bash
#SBATCH --job-name=vggt-cache
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --array=0-15%16
#SBATCH --open-mode=append
#SBATCH --output=cache_logs/shard_%A_%a.out
#SBATCH --error=cache_logs/shard_%A_%a.err

# Parallel track-cache build across as many ckpt GPUs as SLURM will give us.
#
# HOW THE PARALLELISM IS SAFE
# ---------------------------------------------------------------------
# Each array task takes a STRIPE of videos (i % num_shards == shard_index)
# and writes one .pt per video. There is no shared mutable state: tasks
# never write the same file, so no locking or claiming protocol is needed.
# Striping rather than contiguous blocks matters because per-video cost
# scales with video length -- a contiguous split would concentrate all the
# long videos in whichever shard happens to own them, so that task would
# still be running long after the others finished.
#
# WHY IT SURVIVES PREEMPTION (the ckpt partition's normal case)
# ---------------------------------------------------------------------
# Three layers, deliberately overlapping:
#   1. --skip-existing: a requeued task re-scans its stripe and resumes at
#      whatever is still missing, rather than redoing finished work.
#   2. Atomic writes (write .tmp, os.replace): a task killed MID-WRITE
#      leaves only a .tmp, so --skip-existing never mistakes a truncated
#      file for a completed one. Without this, resume would silently
#      produce a corrupt cache -- the worst possible failure here, because
#      torch.load would succeed on some truncated files and training would
#      consume garbage.
#   3. --requeue + the retry loop below: transient failures (a bad node, a
#      CUDA OOM on one unusually long video) are retried in-task instead of
#      losing the whole shard.
#
# %16 throttles concurrency. Raise it to use more of the partition at once;
# ckpt will simply queue whatever it cannot place immediately.

set -uo pipefail   # NOT -e: a failing attempt must fall through to the retry

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd /mmfs1/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
mkdir -p cache_logs

ROOT_PATH=/gscratch/scrubbed/rohanr12/nymeria_blender/train
VGGT_CKPT=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/weights/vggt_omega_1b_512.pt
PHASE1B_CKPT=./query_tracker_out_phase1b/query_tracker_step8000.pt
OUTPUT_DIR=/gscratch/scrubbed/rohanr12/track_cache/train

NUM_SHARDS=${SLURM_ARRAY_TASK_COUNT:-1}
SHARD=${SLURM_ARRAY_TASK_ID:-0}
MAX_ATTEMPTS=5

mkdir -p "${OUTPUT_DIR}"

for f in "${VGGT_CKPT}" "${PHASE1B_CKPT}"; do
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing required checkpoint: ${f}" >&2
        exit 1
    fi
done

echo "[$(date)] shard ${SHARD}/${NUM_SHARDS} starting on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

attempt=1
while (( attempt <= MAX_ATTEMPTS )); do
    echo "[$(date)] attempt ${attempt}/${MAX_ATTEMPTS}"

    python -m query_tracker.utils.build_track_cache \
        --root-path "${ROOT_PATH}" \
        --vggt-checkpoint-path "${VGGT_CKPT}" \
        --query-tracker-checkpoint "${PHASE1B_CKPT}" \
        --output-dir "${OUTPUT_DIR}" \
        --shard-index "${SHARD}" \
        --num-shards "${NUM_SHARDS}" \
	--with-appearance \
    	--with-depth-conf \
        --skip-existing
    status=$?

    if (( status == 0 )); then
        echo "[$(date)] shard ${SHARD} COMPLETE"
        break
    fi

    # Any nonzero exit lands here, including a CUDA OOM on one pathological
    # video. --skip-existing means the retry resumes after whatever already
    # succeeded, so repeated attempts make forward progress rather than
    # looping on the same work.
    echo "[$(date)] attempt ${attempt} failed (exit ${status}); retrying after backoff" >&2
    sleep $(( 30 * attempt ))
    (( attempt++ ))
done

if (( attempt > MAX_ATTEMPTS )); then
    echo "[$(date)] shard ${SHARD} FAILED after ${MAX_ATTEMPTS} attempts" >&2
    exit 1
fi

# Report what this shard actually produced, so a silently-empty shard is
# visible in the log rather than only discovered at training time.
produced=$(ls -1 "${OUTPUT_DIR}"/video_*.pt 2>/dev/null | wc -l)
echo "[$(date)] shard ${SHARD} done; ${produced} cache file(s) now present overall"

