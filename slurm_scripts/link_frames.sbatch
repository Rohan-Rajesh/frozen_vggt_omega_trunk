#!/bin/bash
#SBATCH --job-name=link-frames
#SBATCH --account=cse-ckpt
#SBATCH --partition=ckpt-all
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/link_frames_%j.out
#SBATCH --error=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/link_frames_%j.err

# Gather batch_*/output/step1_frames/<video>/ into one flat frames dir.
#
# NO GPU, NO CONDA. This is pure filesystem work -- stdlib argparse, pathlib,
# shutil, os. PIL is imported at module scope but only CALLED on the --size
# path, so SYMLINK and plain-copy modes run on any python3 on the cluster.
# Requesting a GPU for this would queue behind real GPU work for no reason.
#
# PREEMPTION IS SAFE: link_frames.py resumes. It compares per-video file
# counts and skips videos already complete, so a requeued job picks up where
# it left off. It also detects DANGLING symlinks (a source frame that
# disappeared after linking) -- a case a plain count comparison misses,
# because the source and destination counts drop in step.
#
# mode is the thing to set:
#   symlink  no disk cost, instant, but the tree dies if src_root is purged
#            or moved -- downstream then reports MISSING FRAMES, not an error
#   copy     real files at original resolution; survives the source
#   resize   real files, longest edge resize_px (re-encoded JPEG)
#
# For an assembly you will train against for weeks, prefer copy/resize: on
# scrubbed/ scratch a cleanup turns a symlinked tree into silent data loss.

set -uo pipefail

readonly repo=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk
readonly temp="${repo}/temp"

# --- edit these ------------------------------------------------------
# src_root: the folder holding batch_* dirs (NOT a batch dir itself).
readonly src_root=/gscratch/krishna/aagate/synth-bench-split/train/pipeline_batches
readonly out_dir=/gscratch/scrubbed/rohanr12/blender_synth/train
readonly mode=symlink          # symlink | copy | resize
readonly resize_px=512         # only used when mode=resize
readonly quality=85            # only used when mode=resize
# ---------------------------------------------------------------------

cd "${repo}"
mkdir -p "${temp}"

if [[ ! -d "${src_root}" ]]; then
    echo "ERROR: src_root does not exist: ${src_root}" >&2
    exit 1
fi

n_batches=$(find "${src_root}" -maxdepth 1 -type d -name 'batch_*' | wc -l)
if [[ "${n_batches}" -eq 0 ]]; then
    echo "ERROR: no batch_* dirs directly under ${src_root}" >&2
    echo "       link_frames.py expects <root>/batch_*/output/step1_frames/<video>/" >&2
    echo "       Found instead:" >&2
    ls -1 "${src_root}" 2>/dev/null | head -10 >&2
    exit 1
fi

# step1_frames is the OLD pipeline layout and the only one link_frames.py
# knows (the path is hardcoded). Newer runs use output/curation_frames/
# frames, which would make every batch report [SKIP] and copy nothing --
# so fail loudly here instead of "succeeding" with an empty output dir.
n_with_frames=$(find "${src_root}" -maxdepth 3 -type d -name step1_frames | wc -l)
if [[ "${n_with_frames}" -eq 0 ]]; then
    echo "ERROR: found ${n_batches} batch_* dirs but no */output/step1_frames/" >&2
    echo "       Actual layout under the first batch:" >&2
    find "${src_root}" -maxdepth 1 -type d -name 'batch_*' | head -1 \
        | xargs -I{} find {} -maxdepth 2 -type d >&2
    exit 1
fi

case "${mode}" in
    symlink) args=(--symlink) ;;
    copy)    args=() ;;
    resize)  args=(--size "${resize_px}" --quality "${quality}") ;;
    *)       echo "ERROR: mode must be symlink|copy|resize, got '${mode}'" >&2; exit 1 ;;
esac

echo "[$(date)] starting on $(hostname)"
echo "  src    ${src_root}  (${n_batches} batches, ${n_with_frames} step1_frames dirs)"
echo "  out    ${out_dir}"
echo "  mode   ${mode}"
[[ "${mode}" == "resize" ]] && echo "  resize ${resize_px}px q${quality}"
df -h "$(dirname "${out_dir}")" 2>/dev/null | tail -1

result="${temp}/link_frames_result_${SLURM_JOB_ID:-local}.txt"

python3 query_tracker/utils/link_frames.py \
    "${src_root}" "${out_dir}" "${args[@]}" \
    2>&1 | tee "${result}"

status=${PIPESTATUS[0]}

if [[ "${status}" -eq 0 ]]; then
    n_videos=$(find "${out_dir}" -maxdepth 1 -mindepth 1 -type d | wc -l)
    echo "[$(date)] ${n_videos} video dirs in ${out_dir}"
    # A dangling link reads as a missing frame downstream, never as an
    # error, so surface the count here while the job's own log still says
    # which source it pointed at.
    if [[ "${mode}" == "symlink" ]]; then
        n_dangling=$(find "${out_dir}" -type l ! -exec test -e {} \; -print 2>/dev/null | wc -l)
        echo "[$(date)] dangling links: ${n_dangling}"
        if [[ "${n_dangling}" -gt 0 ]]; then
            echo "WARNING: ${n_dangling} link(s) do not resolve. Their source" >&2
            echo "         under ${src_root} moved or was deleted." >&2
        fi
    fi
fi

echo "[$(date)] exit ${status}; log -> ${result}"
exit "${status}"

