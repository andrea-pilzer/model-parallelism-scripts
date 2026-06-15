# Model Parallelism: Training Large Neural Networks

Practical session materials for the **Durham HPC Days 2026** tutorial by Paul Graham (NVIDIA) and Andrea Pilzer (NVIDIA).

This repository contains the training scripts used during the hands-on session. They demonstrate how different parallelism strategies affect performance when training a large language model (Qwen3-0.6B) across multiple GPUs using [NeMo Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge).

---

## Requirements

- NVIDIA GPU(s) with CUDA 12+
- SLURM cluster
- [NeMo container from NGC](#environment-setup)

---

## Environment setup

The recommended way to run these scripts is with the official **NeMo Docker container from NGC**, which ships with NeMo Megatron Bridge and all dependencies pre-installed.

**Pull the container:**

```bash
docker pull nvcr.io/nvidia/nemo:latest
```

Or with Singularity/Apptainer (common on HPC clusters):

```bash
singularity pull nemo_latest.sif docker://nvcr.io/nvidia/nemo:latest
```

Browse available NeMo container versions at [catalog.ngc.nvidia.com](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo).

> **Note for cluster users:** many HPC systems use Pyxis/Enroot instead of Singularity. Check with your sysadmin how to load a container image in a SLURM job — the `srun` lines in the `.sbatch` scripts will need a `--container-image` flag or equivalent wrapper.

---

## Adapting the scripts to your cluster

Before running, edit the `.sbatch` scripts and replace:

| Placeholder | Replace with |
|---|---|
| `<YOUR_PARTITION>` | Your SLURM partition name (check with `sinfo`) |

The training script reads parallelism settings from environment variables — no code changes needed to switch between scenarios.

Log files are written to `logs/` (created automatically).

---

## Scenarios

All three scenarios train Qwen3-0.6B with `GBS=128` and `MBS=4`, so the model sees the same number of samples per step and loss curves are directly comparable.

### Scenario 1 — Data Parallelism, 1 node (`launch_dp2_1node.sbatch`)

**Config:** PP=1, TP=1, DP=2 — 2 GPUs on a single node

Each GPU holds a full model replica. Gradients are all-reduced over NVLink after each step. This is the fastest configuration for 2-GPU training since no cross-node communication is needed.

```bash
sbatch scripts/launch_dp2_1node.sbatch
```

### Scenario 2 — Data Parallelism, 2 nodes (`launch_dp4_2node.sbatch`)

**Config:** PP=1, TP=1, DP=4 — 4 GPUs across 2 nodes

Scales DP to all 4 GPUs. Every training step requires an all-reduce of the full model's gradients (~1.2 GB) across both nodes. With InfiniBand or Spectrum-X, this scales efficiently. Over slower interconnects, per-GPU throughput drops despite using more GPUs.

```bash
sbatch scripts/launch_dp4_2node.sbatch
```

### Scenario 3 — Data + Pipeline Parallelism, 2 nodes (`launch_dp2_pp2_2node.sbatch`)

**Config:** PP=2, TP=1, DP=2 — 4 GPUs across 2 nodes

Model layers are split across nodes (14 layers per stage for Qwen3-0.6B's 28 layers). Cross-node traffic becomes small activation tensors (~32 MB per microbatch) instead of a full gradient all-reduce (~1.2 GB). Gradient all-reduce for DP stays on NVLink within each node. A pipeline bubble introduces some idle time.

```bash
sbatch scripts/launch_dp2_pp2_2node.sbatch
```

---

## Checking logs

```bash
# List submitted jobs
squeue

# Stream the output of a job
tail -f logs/<JOBID>.out
```

---

## Analysis utilities

The `analysis/` module provides helpers for parsing and comparing training logs from a notebook or Python script (requires `matplotlib`, included in the NeMo container):

```python
from analysis.utils import clean_paths
from analysis.training_analysis import (
    wait_for_completion,
    display_training_logs,
    plot_step_time_comparison,
)

# Poll until training finishes (blocks, checks every 15s)
wait_for_completion("logs/<JOBID>.out")

# Print a filtered view of key metrics
display_training_logs("logs/<JOBID>.out")

# Compare step time and GPU utilisation across scenarios
plot_step_time_comparison([
    ("DP=2, 1 node",     "logs/<JOB1>.out", "#4CAF50"),
    ("DP=4, 2 nodes",    "logs/<JOB2>.out", "#2196F3"),
    ("DP=2+PP=2, 2 nodes", "logs/<JOB3>.out", "#FF9800"),
])
```

---

## Mixed Precision Training

The mixed precision part of the session (BF16, FP8, MXFP8, NVFP4) is demonstrated live on an H100 cluster. To replicate it, follow the official NeMo Megatron Bridge tutorial:

**[reduced_precision_training.ipynb](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/tutorials/training/reduced_precision_training.ipynb)**

> Note: FP8 requires H100 or newer. MXFP8 requires B200+. BF16 works on any Ampere+ GPU.

---

## Further reading

- [NeMo Megatron Bridge repository](https://github.com/NVIDIA-NeMo/Megatron-Bridge)
- [Megatron-LM paper](https://arxiv.org/abs/1909.08053) — tensor and pipeline parallelism
- [Efficient Large-Scale Language Model Training (1F1B pipeline)](https://arxiv.org/abs/2104.04473)
