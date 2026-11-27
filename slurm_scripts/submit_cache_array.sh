#!/bin/bash
# Submit the track-cache build as a SLURM array, sized from the real video
# count, and (by default) keep resubmitting until the cache is complete.
#
#   bash slurm_scripts/submit_cache_array.sh              # submit + auto-resubmit
#   bash slurm_scripts/submit_cache_array.sh --once       # submit one wave, exit
#   bash slurm_scripts/submit_cache_array.sh --status     # how far along, no submit
#   bash slurm_scripts/submit_cache_array.sh --dry-run    # print the sbatch, do nothing
#
# WHY A DRIVER AND NOT A BARE sbatch --array: three things have to agree or
# the build silently under-covers --
#   * num_shards in build_cache_array.sbatch
#   * the --array range
#   * the actual number of videos in annotations.json
# This script reads the video count, computes the shard count from a target
# per-task workload, REWRITES num_shards in the sbatch to match, and submits
# the matching range. Editing one of the three by hand is the failure mode
# it exists to prevent.
#
# AUTO-RESUBMIT: on ckpt-all, tasks get preempted. Rather than watch, this
# polls until every video has a .pt, resubmitting a wave whenever one
# finishes with work outstanding. Each wave uses --skip-existing, so a wave
# only redoes what is genuinely missing and converges. Safe to Ctrl-C --
# work already on disk is kept, and rerunning picks up from there.
#
# CONCURRENCY CAP (%) keeps this from taking the account's whole GPU share.
# Raise it to go faster if the queue is quiet.

set -uo pipefail

readonly repo=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk

# The sbatch is expected ALONGSIDE this script, resolved from $0 rather than
# hardcoded to a directory. The pair lived in temp/ and then moved to
# slurm_scripts/; resolving it this way means moving them again needs no
# edit, and a copy left behind in the old directory can never be the one
# that gets submitted while this one is the one being read.
readonly script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly sbatch_file="${script_dir}/build_cache_array.sbatch"
if [[ ! -f "${sbatch_file}" ]]; then
    echo "ERROR: build_cache_array.sbatch not found next to this script:" >&2
    echo "       expected ${sbatch_file}" >&2
    echo "       Keep the two files in the same directory." >&2
    exit 1
fi

# --- edit these ------------------------------------------------------
readonly videos_per_shard=25     # ~8.25 min/video => ~3.5h, inside the 4h limit
readonly max_concurrent=12       # array throttle: tasks running at once
readonly poll_seconds=300        # how often to re-check when auto-resubmitting
readonly max_waves=40            # give up after this many waves (safety stop)
# ---------------------------------------------------------------------

# Read root_path / output_dir FROM THE SBATCH so there is one source of
# truth. Editing them in two files is how a build ends up writing to a
# directory nobody is reading.
annotations_json=$(grep -E '^readonly annotations_json=' "${sbatch_file}" | head -1 | cut -d= -f2-)
output_dir=$(grep -E '^readonly output_dir=' "${sbatch_file}" | head -1 | cut -d= -f2-)
# Also read the regression target, so the summary below states plainly
# whether this build produces continuous targets. A binary-only rebuild
# that was MEANT to be a regression one is only discoverable afterwards,
# by which point the GPU hours are spent.
targets_jsonl=$(grep -E '^readonly targets_jsonl=' "${sbatch_file}" | head -1 | cut -d= -f2- | tr -d '"')
if [[ -z "${annotations_json}" || -z "${output_dir}" ]]; then
    echo "ERROR: could not read annotations_json/output_dir from ${sbatch_file}" >&2
    exit 1
fi

mode=auto
case "${1:-}" in
    --once)    mode=once ;;
    --status)  mode=status ;;
    --dry-run) mode=dryrun ;;
    "")        mode=auto ;;
    *) echo "usage: $0 [--once|--status|--dry-run]" >&2; exit 1 ;;
esac

if [[ ! -f "${annotations_json}" ]]; then
    echo "ERROR: no annotations.json at ${annotations_json}" >&2
    echo "       (read from ${sbatch_file})" >&2
    exit 1
fi

# Count videos the same way build_track_cache.py enumerates them: the
# "videos" list in annotations.json. python3, not jq -- jq is not guaranteed
# on a login node and this file is large enough that streaming matters.
n_videos=$(python3 -c "
import json, sys
with open('${annotations_json}') as f:
    d = json.load(f)
print(len(d['videos']))
") || { echo "ERROR: could not parse annotations.json" >&2; exit 1; }

n_shards=$(( (n_videos + videos_per_shard - 1) / videos_per_shard ))
[[ "${n_shards}" -lt 1 ]] && n_shards=1

count_done() { ls -1 "${output_dir}"/video_*.pt 2>/dev/null | wc -l | tr -d ' '; }

n_done=$(count_done)
echo "annotations                : ${annotations_json}"
echo "videos in annotations.json : ${n_videos}"
echo "already cached             : ${n_done}"
echo "shards                     : ${n_shards}  (~${videos_per_shard} videos each)"
echo "output                     : ${output_dir}"
if [[ -n "${targets_jsonl}" ]]; then
    # Resolve the join here, on the login node, so a submit that would
    # produce an all-NaN cache is caught before any task starts. Same key
    # normalization the builder uses (bare batch_id on both sides).
    join_report=$(python3 - "${annotations_json}" "${targets_jsonl}" <<'PYJOIN'
import json, sys
ann_path, tgt_path = sys.argv[1], sys.argv[2]
field = "gt_surface_visibility_fraction"
def bare(b):
    return b[len("batch_"):] if isinstance(b, str) and b.startswith("batch_") else b
tgt = {}
with open(tgt_path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get(field) is not None:
            tgt[(bare(r.get("batch_id")), r.get("video"), r.get("obj_id"))] = r[field]
anns = json.load(open(ann_path))["annotations"]
keyed = [a for a in anns if "obj_idx" in a and "video_name" in a]
hit = sum(1 for a in keyed
          if (bare(a.get("batch_id")), a["video_name"], a["obj_idx"]) in tgt)
pct = 100.0 * hit / len(anns) if anns else 0.0
print(f"{hit}|{len(keyed)}|{len(anns)}|{len(tgt)}|{pct:.1f}")
PYJOIN
) || { echo "ERROR: could not resolve the target join" >&2; exit 1; }
    IFS='|' read -r t_hit t_keyed t_anns t_rows t_pct <<< "${join_report}"
    echo "target                     : ${targets_jsonl}"
    echo "  resolvable               : ${t_hit}/${t_anns} annotation(s) (${t_pct}%), ${t_keyed} keyed, ${t_rows} table row(s)"
    if [[ "${t_hit}" -eq 0 ]]; then
        echo
        echo "ERROR: NO annotation resolves a target. Submitting now would spend" >&2
        echo "       GPU hours on a cache whose targets are all NaN." >&2
        echo "       Rebuild annotations.json with build_annotations.py --trust-rle," >&2
        echo "       or set targets_jsonl=\"\" for a deliberate binary-only build." >&2
        exit 1
    fi
else
    echo "target                     : DISABLED (binary-only cache)"
fi

if [[ "${mode}" == "status" ]]; then
    echo
    squeue -u "$USER" -n cache-shard -o "%.18i %.9P %.8T %.10M %.6D %R" 2>/dev/null || true
    # A .tmp left behind means a task died mid-write. Harmless (the atomic
    # rename means it was never counted as done) but worth surfacing.
    n_tmp=$(ls -1 "${output_dir}"/video_*.pt.tmp 2>/dev/null | wc -l | tr -d ' ')
    [[ "${n_tmp}" -gt 0 ]] && echo "note: ${n_tmp} .tmp file(s) from interrupted tasks (safe to delete)"
    exit 0
fi

# Keep num_shards in the sbatch equal to the range submitted here. The
# sbatch asserts index < num_shards, so a stale value fails the task loudly
# rather than silently skipping videos.
if [[ "${mode}" != "dryrun" ]]; then
    if ! grep -qE '^readonly num_shards=' "${sbatch_file}"; then
        echo "ERROR: no 'readonly num_shards=' line in ${sbatch_file}" >&2
        exit 1
    fi
    tmpf=$(mktemp)
    sed -E "s/^readonly num_shards=[0-9]+/readonly num_shards=${n_shards}/" \
        "${sbatch_file}" > "${tmpf}" && mv "${tmpf}" "${sbatch_file}"
    echo "set num_shards=${n_shards} in $(basename "${sbatch_file}")"
fi

readonly array_spec="0-$((n_shards - 1))%${max_concurrent}"

if [[ "${mode}" == "dryrun" ]]; then
    echo
    echo "would run: sbatch --array=${array_spec} ${sbatch_file}"
    exit 0
fi

submit_wave() {
    local out
    out=$(sbatch --array="${array_spec}" "${sbatch_file}" 2>&1) || {
        echo "ERROR: sbatch failed: ${out}" >&2
        return 1
    }
    echo "${out}"
    echo "${out}" | grep -oE '[0-9]+' | tail -1
}

echo
jid=$(submit_wave | tail -1) || exit 1
echo "wave 1 submitted (array ${array_spec}, job ${jid})"

if [[ "${mode}" == "once" ]]; then
    echo
    echo "monitor : bash ${BASH_SOURCE[0]} --status"
    echo "cancel  : scancel ${jid}"
    exit 0
fi

echo "auto-resubmitting until ${n_videos} videos are cached (Ctrl-C is safe)"
wave=1
while :; do
    sleep "${poll_seconds}"
    n_done=$(count_done)
    if [[ "${n_done}" -ge "${n_videos}" ]]; then
        echo "[$(date)] complete: ${n_done}/${n_videos} videos cached"
        break
    fi
    # Still have tasks in the queue? Let them work.
    n_q=$(squeue -u "$USER" -n cache-shard -h 2>/dev/null | wc -l | tr -d ' ')
    if [[ "${n_q}" -gt 0 ]]; then
        echo "[$(date)] ${n_done}/${n_videos} cached, ${n_q} task(s) queued/running"
        continue
    fi
    # Queue is empty but work remains -- preemption or the walltime took
    # tasks out. Resubmit; --skip-existing makes the new wave redo only
    # what is actually missing.
    wave=$((wave + 1))
    if [[ "${wave}" -gt "${max_waves}" ]]; then
        echo "[$(date)] stopping after ${max_waves} waves at ${n_done}/${n_videos}." >&2
        echo "  Something is failing repeatedly rather than being preempted --" >&2
        echo "  check temp/cache_logs/ before resubmitting." >&2
        exit 1
    fi
    echo "[$(date)] ${n_done}/${n_videos} cached, queue empty -- submitting wave ${wave}"
    jid=$(submit_wave | tail -1) || exit 1
done

echo
echo "cache -> ${output_dir}"
echo "videos: $(count_done)"

