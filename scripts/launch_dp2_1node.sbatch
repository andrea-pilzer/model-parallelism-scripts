#!/bin/bash
#SBATCH --job-name=dp2_1node
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH -o logs/%j.out
#SBATCH -e logs/%j.err
#SBATCH --partition=<YOUR_PARTITION>

# Scenario 1: Pure Data Parallelism on a single node (2 NVLink-connected GPUs)
# Config: PP=1, TP=1, DP=2
# All gradient communication stays on NVLink — fastest 2-GPU baseline.

export PP=1
export TP=1
export GBS=128

cd "$(dirname "$0")"
mkdir -p ../logs

srun torchrun --nproc_per_node=2 pretrain_qwen3_0p6b.py
