#!/bin/bash
#SBATCH --job-name=train_vggt
#SBATCH --account=krishna
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:6
#SBATCH --cpus-per-task=24
#SBATCH --mem=384G
#SBATCH --time=72:00:00
#SBATCH --output=slurm_out/slurm_%j.out
#SBATCH --error=slurm_out/slurm_%j.err

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt

cd /gscratch/krishna/rohanr12/vggt

python -u run_vggt.py --input /gscratch/krishna/rohanr12/videomt_data/aea/train/frames --output vggt_results/
