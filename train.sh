#!/bin/bash
#SBATCH --job-name=vggt
#SBATCH --account=krishna
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=320G
#SBATCH --time=24:00:00
#SBATCH --output=train_out/slurm_%j.out
#SBATCH --error=train_out/slurm_%j.err

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt

cd /mmfs1/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk

torchrun --nproc_per_node=4 -m query_tracker.train
