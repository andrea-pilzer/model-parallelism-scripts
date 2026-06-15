#!/bin/bash
#SBATCH --job-name=dp4_2node
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH -o logs/%j.out
#SBATCH -e logs/%j.err
#SBATCH --partition=<YOUR_PARTITION>

# Scenario 2: Pure Data Parallelism across 2 nodes (4 GPUs total)
# Config: PP=1, TP=1, DP=4
# Every step requires an all-reduce of full model gradients (~1.2 GB) across nodes.
# With InfiniBand this scales well; over slower interconnects throughput may drop.

export PP=1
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
