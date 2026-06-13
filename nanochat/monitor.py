"""
Training monitoring with structured wandb integration.

Replaces ad-hoc wandb logging in training scripts with a clean, typed interface.

Usage:
    monitor = TrainingMonitor(config, run_name="my_run")
    monitor.log_hyperparams()

    # In training loop:
    monitor.log_step(StepMetrics(step=100, loss=2.5, ...))

    # On evaluation:
    monitor.log_eval(EvalMetrics(step=100, bpb=1.2, core_metric=0.45))

    monitor.finish()
"""

import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import torch

from nanochat.common import DummyWandb, print0

logger = logging.getLogger(__name__)


@dataclass
class StepMetrics:
    """Metrics collected at each training step (logged every 100 steps)."""

    step: int
    loss: float
    smooth_loss: float
    lr_multiplier: float
    dt: float
    tok_per_sec: float
    mfu: float
    epoch: str

    # Optional fields
    grad_norm: Optional[float] = None
    total_training_flops: Optional[float] = None
    total_training_time: Optional[float] = None


@dataclass
class EvalMetrics:
    """Metrics collected during evaluation passes."""

    step: int
    bpb: float

    # Optional fields
    core_metric: Optional[float] = None
    task_results: Optional[dict] = None
    total_training_flops: Optional[float] = None
    total_training_time: Optional[float] = None


class TrainingMonitor:
    """
    Centralized training monitor that wraps wandb logging behind a typed interface.

    Handles wandb initialization (or DummyWandb fallback), and provides structured
    logging methods for training steps, evaluations, system stats, and text samples.

    Args:
        config: Training configuration. Accepts a TrainingConfig dataclass or a plain dict.
        run_name: wandb run name. Use "dummy" to disable wandb logging entirely.
        project: wandb project name.
    """

    def __init__(self, config: Any, run_name: str = "dummy", project: str = "nanochat"):
        # Store config as a dict regardless of input type
        if hasattr(config, "to_dict"):
            # TrainingConfig and similar classes
            self._config = config.to_dict()
        elif isinstance(config, dict):
            self._config = config
        else:
            # Last resort: try to convert dataclass-like objects
            try:
                from dataclasses import asdict
                self._config = asdict(config)
            except Exception:
                self._config = vars(config) if hasattr(config, "__dict__") else {}

        # Determine whether to use a real wandb run or the dummy stub
        self._use_dummy = run_name == "dummy"
        if self._use_dummy:
            self._wandb = DummyWandb()
            logger.info("TrainingMonitor: using DummyWandb (run_name='dummy')")
        else:
            # Only rank 0 should init wandb; non-master processes get the dummy
            ddp_rank = int(os.environ.get("RANK", 0))
            if ddp_rank != 0:
                self._wandb = DummyWandb()
                logger.info("TrainingMonitor: non-master rank, using DummyWandb")
            else:
                import wandb
                self._wandb = wandb.init(project=project, name=run_name, config=self._config)
                logger.info(f"TrainingMonitor: wandb run '{run_name}' initialized in project '{project}'")

    def log_hyperparams(self) -> None:
        """Log the full training configuration to wandb.config and print a summary."""
        # wandb.config is set during init for real runs, but we update it here
        # to handle cases where config was not passed at init time.
        if not self._use_dummy and hasattr(self._wandb, "config"):
            self._wandb.config.update(self._config, allow_val_change=True)

        # Print a concise summary of key hyperparameters
        summary_keys = [
            "depth", "derived_model_dim", "derived_num_heads", "derived_num_params",
            "derived_num_iterations", "derived_total_batch_size", "derived_grad_accum_steps",
            "embedding_lr", "matrix_lr", "unembedding_lr", "scalar_lr",
            "weight_decay", "derived_weight_decay_scaled", "max_seq_len",
            "device_batch_size", "warmup_steps",
        ]
        print0("=" * 60)
        print0("Training Configuration Summary")
        print0("=" * 60)
        for key in summary_keys:
            if key in self._config:
                print0(f"  {key}: {self._config[key]}")
        print0("=" * 60)

    def log_step(self, metrics: StepMetrics) -> None:
        """
        Log per-step training metrics to wandb (intended to be called every step,
        but only pushes to wandb every 100 steps to avoid excessive logging).

        Args:
            metrics: A StepMetrics instance with current step data.
        """
        if metrics.step % 100 != 0:
            return

        log_data: dict[str, Any] = {
            "step": metrics.step,
            "train/loss": metrics.smooth_loss,
            "train/lrm": metrics.lr_multiplier,
            "train/dt": metrics.dt,
            "train/tok_per_sec": metrics.tok_per_sec,
            "train/mfu": metrics.mfu,
            "train/epoch": metrics.epoch,
        }
        if metrics.total_training_flops is not None:
            log_data["total_training_flops"] = metrics.total_training_flops
        if metrics.total_training_time is not None:
            log_data["total_training_time"] = metrics.total_training_time
        if metrics.grad_norm is not None:
            log_data["train/grad_norm"] = metrics.grad_norm

        self._wandb.log(log_data)

    def log_eval(self, metrics: EvalMetrics) -> None:
        """
        Log evaluation metrics (validation BPB and optionally the CORE metric breakdown).

        Args:
            metrics: An EvalMetrics instance with evaluation results.
        """
        log_data: dict[str, Any] = {
            "step": metrics.step,
            "val/bpb": metrics.bpb,
        }
        if metrics.total_training_flops is not None:
            log_data["total_training_flops"] = metrics.total_training_flops
        if metrics.total_training_time is not None:
            log_data["total_training_time"] = metrics.total_training_time
        if metrics.core_metric is not None:
            log_data["core_metric"] = metrics.core_metric
        if metrics.task_results is not None:
            log_data["centered_results"] = metrics.task_results

        self._wandb.log(log_data)

    def log_system(self) -> None:
        """Log current GPU memory usage and peak memory to wandb."""
        if not torch.cuda.is_available():
            return

        allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        peak_allocated_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

        log_data = {
            "system/gpu_allocated_gb": allocated_gb,
            "system/gpu_reserved_gb": reserved_gb,
            "system/gpu_peak_allocated_gb": peak_allocated_gb,
            "system/gpu_peak_reserved_gb": peak_reserved_gb,
        }
        self._wandb.log(log_data)
        print0(
            f"GPU memory: {allocated_gb:.2f} GB allocated, "
            f"{reserved_gb:.2f} GB reserved, "
            f"{peak_allocated_gb:.2f} GB peak allocated"
        )

    def log_samples(self, step: int, samples: list) -> None:
        """
        Log generated text samples to wandb.

        Args:
            step: Current training step.
            samples: List of generated text strings.
        """
        if not samples:
            return

        # Build a simple text block with numbered samples
        text = "\n\n".join(f"--- Sample {i+1} ---\n{s}" for i, s in enumerate(samples))
        log_data = {
            "step": step,
            "samples": text,
        }
        self._wandb.log(log_data)

    def finish(self) -> None:
        """Finish the wandb run."""
        self._wandb.finish()
        logger.info("TrainingMonitor: wandb run finished")
