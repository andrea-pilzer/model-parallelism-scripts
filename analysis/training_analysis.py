"""Utilities for parsing and visualising NeMo Megatron Bridge training logs."""

import re
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Log polling
# ---------------------------------------------------------------------------

def wait_for_completion(log_path: str, total_iters: int = 10, poll_interval: int = 15) -> int:
    """Block until the training log reports all iterations are done.

    Returns the number of completed iterations found.
    """
    pattern = re.compile(r"iteration\s+(\d+)/\s*(\d+)")
    completed = 0
    while True:
        p = Path(log_path)
        if p.exists():
            text = p.read_text(errors="replace")
            matches = pattern.findall(text)
            if matches:
                completed = max(int(m[0]) for m in matches)
                if completed >= total_iters:
                    print(f"Training reached iteration {completed}/{total_iters}.\n\n{completed}")
                    return completed
        time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

def _parse_log(log_path: str) -> dict:
    """Extract step times, GPU utilisation, and iteration metrics from a log file."""
    text = Path(log_path).read_text(errors="replace")

    step_times = [float(x) for x in re.findall(r"Step Time\s*:\s*([\d.]+)s", text)]
    gpu_utils = [float(x) for x in re.findall(r"GPU utilization:\s*([\d.]+)", text)]
    iter_times_ms = [float(x) for x in re.findall(
        r"elapsed time per iteration \(ms\):\s*([\d.]+)", text)]
    losses = [float(x) for x in re.findall(r"lm loss:\s*([\d.E+\-]+)", text)]

    return {
        "step_times": step_times,
        "gpu_utils": gpu_utils,
        "iter_times_ms": iter_times_ms,
        "losses": losses,
        "raw": text,
    }


def display_training_logs(log_path: str) -> None:
    """Print a filtered view of the training log: header, step metrics, and final summary."""
    text = Path(log_path).read_text(errors="replace")

    # Strip ANSI escape codes for clean terminal output
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)

    keep_patterns = [
        r"PARALLELISM TEST",
        r"iterations_to_skip",
        r"Starting training loop",
        r"Step Time",
        r"iteration\s+\d+/",
        r"Number of parameters",
        r"memory \(GB\)",
        r"saving checkpoint",
        r"validation loss",
    ]
    combined = re.compile("|".join(keep_patterns))

    for line in clean.splitlines():
        if combined.search(line):
            print(line)


# ---------------------------------------------------------------------------
# Comparison plot
# ---------------------------------------------------------------------------

def plot_step_time_comparison(
    scenarios: list[tuple[str, str, str]],
    skip_first: bool = True,
) -> None:
    """Plot step time and GPU utilisation for multiple training scenarios.

    Args:
        scenarios: list of (label, log_path, hex_color)
        skip_first: skip iteration 1 (always slower due to init overhead)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not found — are you running inside the NeMo container?")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax_time, ax_gpu = axes

    for label, log_path, color in scenarios:
        data = _parse_log(log_path)
        step_times = data["step_times"]
        gpu_utils = data["gpu_utils"]

        if skip_first:
            step_times = step_times[1:]
            gpu_utils = gpu_utils[1:]

        iters = range(2, 2 + len(step_times)) if skip_first else range(1, 1 + len(step_times))

        ax_time.plot(list(iters), step_times, marker="o", label=label, color=color)
        ax_gpu.plot(list(iters), gpu_utils, marker="o", label=label, color=color)

    ax_time.set_title("Step Time (s)")
    ax_time.set_xlabel("Iteration")
    ax_time.set_ylabel("Seconds")
    ax_time.legend()
    ax_time.grid(True, alpha=0.3)

    ax_gpu.set_title("GPU Utilisation (TFLOP/s/GPU)")
    ax_gpu.set_xlabel("Iteration")
    ax_gpu.set_ylabel("TFLOP/s/GPU")
    ax_gpu.legend()
    ax_gpu.grid(True, alpha=0.3)

    if skip_first:
        fig.suptitle("Steady-state performance (iteration 1 excluded — init overhead)", fontsize=10)

    plt.tight_layout()
    plt.show()
