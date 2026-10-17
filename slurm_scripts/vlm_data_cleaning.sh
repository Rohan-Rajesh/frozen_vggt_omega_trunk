#!/bin/bash
#SBATCH --job-name=vggt
#SBATCH --account=krishna
#SBATCH --partition=gpu-a40
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=train_out/slurm_%j.out
#SBATCH --error=train_out/slurm_%j.err

source /gscratch/krishna/rohanr12/miniconda3/etc/profile.d/conda.sh
conda activate vggt

cd /mmfs1/gscratch/krishna/rohanr12/frozen_vggt_omega_trunk

python -m query_tracker.utils.vlm_annotation_check --annotations-path ./annotations/nymeria/masks/valid.json --frames-root /gscratch/krishna/rohanr12/videomt_data/aea_sym/valid/frames/ --output-path ./temp/nymeria_valid_ann_offenders.jsonl --vllm-base-url http://g3072:8000/v1 --model Qwen/Qwen3.5-4B
