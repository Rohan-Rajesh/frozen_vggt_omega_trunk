#!/bin/bash
#SBATCH --job-name=cache-shard
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --constraint="l40|l40s|a40|a100|h200|rtx6k"
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/cache_logs/shard_%A_%a.out
#SBATCH --error=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/cache_logs/shard_%A_%a.err

# Build the phase-2 track cache with the NORMAL forward pass (discovered
# tracks, not GT boxes), as a SLURM ARRAY: one task per shard, all queued at
# once, scheduler decides how many run concurrently.
#
# ONE TASK = ONE SHARD. SLURM_ARRAY_TASK_ID becomes --shard-index, so the
# array index IS the shard assignment and nothing needs to coordinate.
# build_track_cache.py partitions by `i % num_shards == shard_index`, which
# is INTERLEAVED, not contiguous -- every shard draws videos from across the
# whole list, so each one sees a similar mix of easy and hard videos and
# finishes in a similar time. A contiguous split would put all of one batch
# in one shard.
#
# WHY AN ARRAY AND NOT N SEPARATE SUBMISSIONS: one job id to monitor, cancel
# or requeue; the scheduler backfills tasks as nodes free up without
# resubmission; and %<n> on the array spec caps concurrency so this does not
# monopolise the account's GPU share.
#
# PREEMPTION IS SAFE AND LOSSLESS, by three mechanisms that must all hold:
#   1. ONE .pt PER VIDEO, named by video id. Shards never write the same
#      file, so there is no cross-task collision even though they share
#      --output-dir.
#   2. ATOMIC WRITE. build_track_cache.py writes <out>.pt.tmp then
#      os.replace()s it. A task killed mid-write leaves only the .tmp, so a
#      truncated file can never be mistaken for a finished one.
#   3. --skip-existing. A requeued task re-scans its shard and skips videos
#      already on disk, so it resumes at per-video granularity.
# All three are already in the builder. Do not remove --skip-existing: with
# --requeue it is the difference between resuming and restarting.
#
# TIME LIMIT IS PER TASK, deliberately short (4h). ckpt-all preemption risk
# scales with requested walltime, and a short limit backfills into gaps a
# 12h request would not fit. With --skip-existing, a task that hits the wall
# mid-shard loses only the video in flight -- so prefer MORE SHARDS over a
# longer limit. Raise num_shards, not --time.
#
# CONTINUOUS REGRESSION TARGET. --targets-jsonl makes each cached track
# carry gt_surface_visibility_fraction alongside the binary accept/reject
# bit, resolved through the annotation's (batch_id, video_name, obj_idx)
# join keys. The target lives ONLY in the pipeline's joined table, never in
# objects.jsonl, which is why annotations.json carries keys rather than the
# value itself.
#
# TWO THINGS MUST HOLD or every target silently resolves to NaN:
#   1. annotations.json must carry the join keys. Rebuild it with the
#      current build_annotations.py -- and pass --trust-rle, without which
#      an objects.jsonl lacking segmentation.frames_with_mask excludes
#      every rejected-stage object (measured: 9166 rows, 0 with the field,
#      so all 1786 rejected rows were dropped, ~1226 of which have a
#      target). Verified on this tree: 2585 records, 1823 resolved (70.5%).
#   2. targets_jsonl must be the JOINED table, not objects.jsonl.
# The builder refuses to start if the annotations carry no keys, and prints
# a resolution count plus the target's distribution at the end. A build
# reporting "0 with continuous target" is a join failure, not a hard task.
#
# This cache serves BOTH heads: a track with a label but no target is still
# cached (target NaN) and the trainer masks it. Add --require-target only
# for a pure regression cache -- it drops label-only tracks, which is what
# you want if the binary head is finished with.
#
# SIZING num_shards: measured cost on the probe was ~8.25 min/video on an
# rtx6k (Turing, fp32 -- a40/l40/a100 are faster). A 4h task therefore
# clears roughly 25-30 videos pessimistically. Set num_shards so that
#     total_videos / num_shards  <=  ~25
# and the array finishes in one pass with no requeue needed. Overshooting is
# cheap (idle tasks exit immediately); undershooting means waiting on
# requeues.

set -uo pipefail

readonly repo=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
readonly temp="${repo}/temp"

# --- edit these ------------------------------------------------------
# annotations.json and the frames live in DIFFERENT places, and the frames
# are the pipeline's batch_* tree rather than one flat dir -- so all three
# are set independently. frames_subpath MUST match what build_annotations.py
# was given, or every video resolves to nothing (the builder says so loudly).
readonly annotations_json=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/annotations/blender_synth/train.json
readonly dataset_root=/gscratch/krishna/aagate/synth-bench-split/train/pipeline_batches
readonly frames_subpath=output/step1_frames
readonly output_dir=/gscratch/scrubbed/rohanr12/track_cache_train
# Joined table holding the continuous target. Set to "" to build a
# binary-only cache (the pre-regression behaviour).
readonly targets_jsonl=/gscratch/krishna/aagate/synth-bench-work/label_study/train_pipeline_joined_geom.jsonl
readonly target_field=gt_surface_visibility_fraction
readonly vggt_ckpt="${repo}/weights/vggt_omega_1b_512.pt"
readonly phase1b_ckpt="${repo}/query_tracker_out_phase1b/query_tracker_step8000.pt"
readonly num_shards=37          # MUST equal the array size used at submit
readonly appearance_seed=0      # MUST match every other build and the probe
# ---------------------------------------------------------------------

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt
cd "${repo}"

readonly shard_index="${SLURM_ARRAY_TASK_ID:-0}"

# A bare `sbatch` with no --array leaves SLURM_ARRAY_TASK_ID unset, which
# would silently build shard 0 only and look like a finished cache. Fail
# instead -- submit_cache_array.sh always passes --array.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: not an array task (SLURM_ARRAY_TASK_ID unset)." >&2
    echo "       Submit via: bash slurm_scripts/submit_cache_array.sh" >&2
    exit 1
fi

if [[ "${shard_index}" -ge "${num_shards}" ]]; then
    echo "ERROR: array index ${shard_index} >= num_shards ${num_shards}." >&2
    echo "       Videos in shards >= num_shards would never be built." >&2
    exit 1
fi

for f in "${vggt_ckpt}" "${phase1b_ckpt}"; do
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing checkpoint: ${f}" >&2
        exit 1
    fi
done
if [[ ! -f "${annotations_json}" ]]; then
    echo "ERROR: no annotations.json at: ${annotations_json}" >&2
    exit 1
fi
if [[ ! -d "${dataset_root}" ]]; then
    echo "ERROR: dataset_root does not exist: ${dataset_root}" >&2
    exit 1
fi
n_batches=$(find "${dataset_root}" -maxdepth 1 -type d -name 'batch_*' 2>/dev/null | wc -l)
if [[ "${n_batches}" -eq 0 ]]; then
    echo "ERROR: no batch_* dirs directly under ${dataset_root}" >&2
    echo "       dataset_root is the PARENT of the batch dirs, not a batch dir." >&2
    exit 1
fi
# Catch a wrong frames_subpath HERE rather than after a GPU is allocated:
# a mismatch makes every video unresolvable and the shard does nothing.
n_sub=$(find "${dataset_root}" -maxdepth 1 -type d -name 'batch_*' | head -1 | xargs -I{} test -d "{}/${frames_subpath}" && echo 1 || echo 0)
if [[ "${n_sub}" -ne 1 ]]; then
    echo "ERROR: frames_subpath '${frames_subpath}' not found in the first batch dir." >&2
    echo "       Actual dirs under it:" >&2
    find "${dataset_root}" -maxdepth 1 -type d -name 'batch_*' | head -1 | xargs -I{} find {} -maxdepth 2 -type d >&2
    exit 1
fi

# Validate the target chain BEFORE a GPU is allocated. A broken join costs
# a whole rebuild and shows up only as a cache full of NaN targets, which
# trains to a constant and reports a plausible-looking loss.
target_args=()
if [[ -n "${targets_jsonl}" ]]; then
    if [[ ! -f "${targets_jsonl}" ]]; then
        echo "ERROR: targets_jsonl does not exist: ${targets_jsonl}" >&2
        exit 1
    fi
    # The joined table must actually contain the target column, and the
    # annotations must carry join keys. Checking both here turns two silent
    # all-NaN failure modes into one loud preflight error.
    python - "${annotations_json}" "${targets_jsonl}" "${target_field}" <<'PYCHECK'
import json, sys
ann_path, tgt_path, field = sys.argv[1], sys.argv[2], sys.argv[3]
with open(ann_path) as f:
    anns = json.load(f)["annotations"]
keyed = sum(1 for a in anns if "obj_idx" in a and "video_name" in a)
if keyed == 0:
    sys.exit(
        f"ERROR: no annotation in {ann_path} carries obj_idx/video_name.\n"
        f"       It predates the join keys, so no target can resolve.\n"
        f"       Rebuild with build_annotations.py --trust-rle.")
n_tgt = 0
with open(tgt_path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if json.loads(line).get(field) is not None:
            n_tgt += 1
if n_tgt == 0:
    sys.exit(f"ERROR: no row in {tgt_path} has a non-null '{field}'.\n"
             f"       Wrong field name, or this is not the joined table.")
print(f"  targets: {keyed}/{len(anns)} annotation(s) keyed, "
      f"{n_tgt} row(s) with '{field}'")
PYCHECK
    if [[ $? -ne 0 ]]; then
        exit 1
    fi
    target_args=(--targets-jsonl "${targets_jsonl}" --target-field "${target_field}")
else
    echo "  targets: DISABLED (binary-only cache)"
fi

mkdir -p "${output_dir}" "${temp}/cache_logs"

echo "[$(date)] shard ${shard_index}/${num_shards} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "  batches: ${n_batches} under ${dataset_root}"
echo "  already cached (all shards): $(ls -1 "${output_dir}"/video_*.pt 2>/dev/null | wc -l) video(s)"

# --skip-existing is load-bearing under --requeue (see header).
# --depth-conf-chunk bounds VRAM: the depth pass is O(tokens^2) in the chunk,
# so 5 frames peaks near 1.6 GiB where 64 would need 268 GiB. Raising this
# grows memory QUADRATICALLY.
python -u -m query_tracker.utils.build_track_cache --root-path "${dataset_root}" --annotations-json "${annotations_json}" --dataset-root "${dataset_root}" --frames-subpath "${frames_subpath}" --output-dir "${output_dir}" --vggt-checkpoint-path "${vggt_ckpt}" --query-tracker-checkpoint "${phase1b_ckpt}" --shard-index "${shard_index}" --num-shards "${num_shards}" --with-appearance --with-depth-conf --appearance-seed "${appearance_seed}" --depth-conf-chunk 5 --skip-existing ${target_args[@]+"${target_args[@]}"}

status=$?

nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
echo "[$(date)] shard ${shard_index} exit ${status}"
echo "  cached now (all shards): $(ls -1 "${output_dir}"/video_*.pt 2>/dev/null | wc -l) video(s)"
exit "${status}"

