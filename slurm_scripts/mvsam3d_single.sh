#!/bin/bash
#SBATCH --job-name=mvsam3d_single
#SBATCH --account=cse
#SBATCH --partition=gpu-a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=mvsam3d_out/%x_%j.out
#SBATCH --error=mvsam3d_out/%x_%j.err

set -euo pipefail

module load cuda/12.8.1

export SCRATCH_DIR=/gscratch/scrubbed/aagate
export MVSAM3D_DIR=$SCRATCH_DIR/MV-SAM3D
export CONDA_PREFIX=$SCRATCH_DIR/mvsam3d_env
export VIRTUAL_ENV=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKER=/gscratch/krishna/aagate/nymeria_run_2026-09/snapshot/3d-asset-gen/pipeline/src/6_mvsam3d_worker.py
OUT=/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/mvsam3d_out/scene_object_a   # .glb gets appended
mkdir -p "$(dirname "$OUT")"

nvidia-smi   # sanity check the GPU is visible

python "$WORKER" \
  --image_dir   /gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/mvsam3d/video_34/object_1/images \
  --mask_dir   /gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/temp/mvsam3d/video_34/object_1/object_1 \
  --object_name object_a \
  --model_dir   $SCRATCH_DIR/sam3d_models \
  --output      "$OUT"
