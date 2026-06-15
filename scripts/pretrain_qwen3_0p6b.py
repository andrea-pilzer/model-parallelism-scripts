#!/usr/bin/env python3
"""
Qwen3-0.6B pretraining script for testing parallelism strategies.

Reads PP and TP from environment variables (defaults: PP=1, TP=1).
DP is auto-computed as world_size / (PP * TP).

Usage via sbatch:
    PP=1 TP=1  ->  pure data parallelism
    PP=2 TP=1  ->  pipeline + data parallelism
    PP=1 TP=2  ->  tensor + data parallelism

Run inside the NeMo NGC container (see README for setup).
"""

import os

from megatron.bridge.recipes.qwen import qwen3_600m_pretrain_config as pretrain_config
from megatron.bridge.training.gpt_step import forward_step
from megatron.bridge.training.pretrain import pretrain

MODEL_SIZE = "Qwen3-0.6B"

PP = int(os.getenv("PP", "1"))
TP = int(os.getenv("TP", "1"))
MBS = int(os.getenv("MBS", "4"))
GBS = int(os.getenv("GBS", "64"))

LOG_DIR = os.getenv("LOG_DIR", os.path.join(os.path.dirname(__file__), "..", "logs"))


def main() -> None:
    config = pretrain_config(
        hf_path=f"Qwen/{MODEL_SIZE}",  # HuggingFace Hub model ID
        mock=True,           # uses synthetic data; replace with your dataset
        use_null_tokenizer=False,
    )
    config.logger.log_interval = 1

    config.model.tensor_model_parallel_size = TP
    config.model.pipeline_model_parallel_size = PP
    config.model.context_parallel_size = 1
    config.model.sequence_parallel = False
    config.model.expert_model_parallel_size = 1
    config.model.cuda_graph_impl = "none"
    config.model.cuda_graph_scope = []

    config.dist.use_gloo_process_groups = False
    config.dist.distributed_timeout_minutes = 10
    config.dist.disable_jit_fuser = True
    config.dataset.num_workers = 1

    checkpoint_dir = os.path.join(LOG_DIR, "checkpoints")
    config.checkpoint.save = checkpoint_dir
    config.checkpoint.load = checkpoint_dir
    config.checkpoint.save_interval = 100
    config.checkpoint.most_recent_k = 1
    config.checkpoint.async_save = False

    config.train.micro_batch_size = MBS
    config.train.global_batch_size = GBS
    config.train.eval_iters = 1
    config.train.train_iters = 10
    config.scheduler.lr_warmup_iters = 2

    world_size = int(os.getenv("WORLD_SIZE", "1"))
    dp = world_size // (PP * TP)

    print("=" * 70)
    print(f"PARALLELISM TEST: Qwen3-0.6B")
    print(f"  World Size: {world_size}")
    print(f"  TP={TP}, PP={PP}, DP={dp}")
    print(f"  GBS={GBS}, MBS={MBS}")
    print(f"  Train Iters: {config.train.train_iters}")
    print("=" * 70)

    pretrain(config=config, forward_step_func=forward_step)


if __name__ == "__main__":
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["NVTE_TORCH_COMPILE"] = "0"
    main()
