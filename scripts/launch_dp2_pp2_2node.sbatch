#!/bin/bash
#SBATCH --job-name=dp2_pp2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH -o logs/%j.out
#SBATCH -e logs/%j.err
#SBATCH --partition=<YOUR_PARTITION>

# Scenario 3: Data Parallelism + Pipeline Parallelism across 2 nodes (4 GPUs total)
# Config: PP=2, TP=1, DP=2
# Model layers are split across nodes (14 layers each for Qwen3-0.6B with 28 layers).
# Cross-node traffic is small activation tensors (~32 MB) instead of full gradient
# all-reduce (~1.2 GB). Gradient all-reduce stays on NVLink within each node.
#
# Rank mapping (Megatron tp-dp-pp ordering):
#   Rank 0: node1, GPU 0 — pp_stage=0, dp_rank=0
#   Rank 1: node1, GPU 1 — pp_stage=0, dp_rank=1
#   Rank 2: node2, GPU 0 — pp_stage=1, dp_rank=0
#   Rank 3: node2, GPU 1 — pp_stage=1, dp_rank=1

export PP=2
export TP=1
export GBS=128

cd "$(dirname "$0")"
mkdir -p ../logs

MASTER_HOSTNAME=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$(getent hosts "$MASTER_HOSTNAME" | awk '{print $1}')
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

srun bash -c 'torchrun \
    --nnodes='"$SLURM_NNODES"' \
    --nproc_per_node=2 \
    --rdzv_id='"$SLURM_JOB_ID"' \
    --rdzv_backend=c10d \
    --rdzv_endpoint='"$MASTER_ADDR"':'"$MASTER_PORT"' \
    pretrain_qwen3_0p6b.py'
