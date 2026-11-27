#!/bin/bash
#SBATCH --job-name=vggt
#SBATCH --account=cse
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=train_out/slurm_%j.out
#SBATCH --error=train_out/slurm_%j.err

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt

cd /mmfs1/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk

#torchrun --nproc_per_node=2 -m query_tracker.train
torchrun --nproc_per_node=1 -m query_tracker.train \
    --finetune-checkpoint /gscratch/krishna/rohanr12/frozen_vggt_omega_trunk/query_tracker_out_archive/nymeria_blender_latest.pt \
    --freeze-box-branch \
    --finetune-iters 5000 \
    --finetune-lr 3e-4 \
    --output-dir ./query_tracker_out_phase2 \
    --checkpoint-every 1000 \
    --eval-every 1000

