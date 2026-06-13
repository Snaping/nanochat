"""
Configuration system for nanochat.

Encapsulates the auto-calculation cascade that derives all training hyperparameters
from a single `--depth` parameter, with support for YAML config files and CLI overrides.

The auto-calculation cascade:
    depth → model_dim → scaling_params → target_tokens → batch_size → lr_scale → weight_decay → iterations

Usage:
    # From depth (primary entry point)
    config = ConfigFactory.from_depth(20)

    # From YAML file with CLI overrides
    config = ConfigFactory.from_yaml("configs/default.yaml", depth=24)

    # From argparse namespace (backward compatibility)
    config = ConfigFactory.from_argparse(args)
"""

import os
import math
import copy
import logging
from dataclasses import dataclass, field, asdict, fields
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """
    Complete training configuration with user-specified and derived hyperparameters.

    User-specified fields are set directly (via CLI, YAML, or code).
    Derived fields (starting with `derived_`) are computed by ConfigFactory._compute_derived().
    """

    # ---- User-specified: Model architecture ----
    depth: int = 20
    aspect_ratio: int = 64            # model_dim = depth * aspect_ratio (rounded to head_dim)
    head_dim: int = 128               # target attention head dimension
    max_seq_len: int = 2048           # max context length
    window_pattern: str = "SSSL"      # sliding window attention pattern

    # ---- User-specified: Training horizon (priority: num_iterations > target_flops > target_param_data_ratio) ----
    num_iterations: int = -1           # explicit steps (-1 = auto)
    target_flops: float = -1.0         # target FLOPS budget (-1 = disable)
    target_param_data_ratio: float = 12.0  # Chinchilla-style data:param ratio

    # ---- User-specified: Optimization ----
    device_batch_size: int = 32        # per-GPU batch size
    total_batch_size: int = -1         # total batch in tokens (-1 = auto)
    embedding_lr: float = 0.3
    unembedding_lr: float = 0.008
    matrix_lr: float = 0.02
    weight_decay: float = 0.28
    scalar_lr: float = 0.5
    warmup_steps: int = 40
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05

    # ---- User-specified: Runtime ----
    fp8: bool = False
    fp8_recipe: str = "tensorwise"
    device_type: str = ""
    run: str = "dummy"
    resume_from_step: int = -1
    model_tag: Optional[str] = None

    # ---- User-specified: Evaluation ----
    eval_every: int = 250
    eval_tokens: int = 80 * 524288
    core_metric_every: int = 2000
    core_metric_max_per_task: int = 500
    sample_every: int = 2000
    save_every: int = -1

    # ---- Derived: Model dimensions (computed by ConfigFactory) ----
    derived_model_dim: int = 0
    derived_num_heads: int = 0
    derived_num_scaling_params: int = 0
    derived_num_params: int = 0
    derived_flops_per_token: int = 0

    # ---- Derived: Training schedule (computed by ConfigFactory) ----
    derived_target_tokens: int = 0
    derived_total_batch_size: int = 0
    derived_batch_lr_scale: float = 1.0
    derived_weight_decay_scaled: float = 0.0
    derived_num_iterations: int = 0
    derived_total_tokens: int = 0
    derived_grad_accum_steps: int = 0

    # ---- Derived: Reference model constants ----
    derived_d_ref_scaling_params: int = 0

    def to_dict(self):
        """Serialize to dict, suitable for JSON/YAML output."""
        return asdict(self)

    def user_config_dict(self):
        """Return only user-specified fields (no derived_ fields)."""
        return {k: v for k, v in asdict(self).items() if not k.startswith("derived_")}

    def derived_config_dict(self):
        """Return only derived fields."""
        return {k: v for k, v in asdict(self).items() if k.startswith("derived_")}


class ConfigFactory:
    """
    Factory for creating TrainingConfig with all derived hyperparameters computed.

    The auto-calculation cascade derives all training hyperparameters from `depth`:
    1. model_dim = ceil(depth * aspect_ratio / head_dim) * head_dim
    2. Build meta model → count scaling_params (transformer_matrices + lm_head)
    3. target_tokens = ratio * scaling_params
    4. batch_size = B_REF * (tokens / D_REF)^0.383 → nearest power of 2
    5. lr_scale = sqrt(batch / B_REF)
    6. weight_decay = wd * sqrt(B / B_REF) * (D_REF / tokens)
    7. iterations = target_tokens / batch_size (or from flops/explicit)

    Reference model: d12 with empirically optimal batch size B_REF = 2^19 ≈ 524K tokens.
    """

    B_REF = 2 ** 19  # empirically optimal batch size for d12 reference model
    REFERENCE_DEPTH = 12

    @classmethod
    def from_depth(cls, depth, vocab_size=32768, **overrides):
        """
        Primary entry point: create a complete config from depth + optional overrides.

        Args:
            depth: Number of transformer layers (the master dial)
            vocab_size: Vocabulary size (needed for model parameter counting)
            **overrides: Any TrainingConfig field can be overridden

        Returns:
            TrainingConfig with all derived fields computed
        """
        config = TrainingConfig(depth=depth)
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
            else:
                logger.warning(f"Unknown config key '{key}' ignored")
        return cls._compute_derived(config, vocab_size)

    @classmethod
    def from_yaml(cls, path, vocab_size=32768, **overrides):
        """
        Load config from YAML file, with CLI overrides taking precedence.

        Args:
            path: Path to YAML config file
            vocab_size: Vocabulary size
            **overrides: Override any field (CLI args win over YAML)

        Returns:
            TrainingConfig with all derived fields computed
        """
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML config support. Install with: pip install pyyaml")

        with open(path, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f) or {}

        # Merge: YAML values override defaults, CLI overrides override YAML
        merged = {**yaml_config, **overrides}

        # Extract vocab_size if specified in YAML
        if "vocab_size" in merged:
            vocab_size = merged.pop("vocab_size")

        depth = merged.pop("depth", 20)
        return cls.from_depth(depth, vocab_size=vocab_size, **merged)

    @classmethod
    def from_argparse(cls, args, vocab_size=32768):
        """
        Create config from argparse namespace (backward compatibility bridge).

        Args:
            args: argparse.Namespace from base_train.py
            vocab_size: Vocabulary size

        Returns:
            TrainingConfig with all derived fields computed
        """
        # Map argparse fields to TrainingConfig fields
        arg_map = {
            "depth": "depth",
            "aspect_ratio": "aspect_ratio",
            "head_dim": "head_dim",
            "max_seq_len": "max_seq_len",
            "window_pattern": "window_pattern",
            "num_iterations": "num_iterations",
            "target_flops": "target_flops",
            "target_param_data_ratio": "target_param_data_ratio",
            "device_batch_size": "device_batch_size",
            "total_batch_size": "total_batch_size",
            "embedding_lr": "embedding_lr",
            "unembedding_lr": "unembedding_lr",
            "matrix_lr": "matrix_lr",
            "weight_decay": "weight_decay",
            "scalar_lr": "scalar_lr",
            "warmup_steps": "warmup_steps",
            "warmdown_ratio": "warmdown_ratio",
            "final_lr_frac": "final_lr_frac",
            "fp8": "fp8",
            "fp8_recipe": "fp8_recipe",
            "device_type": "device_type",
            "run": "run",
            "resume_from_step": "resume_from_step",
            "model_tag": "model_tag",
            "eval_every": "eval_every",
            "eval_tokens": "eval_tokens",
            "core_metric_every": "core_metric_every",
            "core_metric_max_per_task": "core_metric_max_per_task",
            "sample_every": "sample_every",
            "save_every": "save_every",
        }

        overrides = {}
        for arg_key, config_key in arg_map.items():
            if hasattr(args, arg_key):
                overrides[config_key] = getattr(args, arg_key)

        depth = overrides.pop("depth", 20)
        return cls.from_depth(depth, vocab_size=vocab_size, **overrides)

    @classmethod
    def _compute_derived(cls, config, vocab_size):
        """
        Core: the auto-calculation cascade.

        Computes all derived_ fields from user-specified fields.
        This is extracted from base_train.py lines 129-305.
        """
        import torch
        from nanochat.models.gpt import GPT, GPTConfig

        depth = config.depth
        aspect_ratio = config.aspect_ratio
        head_dim = config.head_dim

        # Step 1: Compute model dimensions
        base_dim = depth * aspect_ratio
        model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
        num_heads = model_dim // head_dim
        config.derived_model_dim = model_dim
        config.derived_num_heads = num_heads

        # Step 2: Build model on meta device to count parameters
        gpt_config = GPTConfig(
            sequence_len=config.max_seq_len,
            vocab_size=vocab_size,
            n_layer=depth,
            n_head=num_heads,
            n_kv_head=num_heads,
            n_embd=model_dim,
            window_pattern=config.window_pattern,
        )
        with torch.device("meta"):
            model = GPT(gpt_config)

        param_counts = model.num_scaling_params()
        config.derived_num_params = param_counts["total"]

        # Scaling params: transformer_matrices + lm_head (cleanest for scaling laws)
        scaling_params = param_counts["transformer_matrices"] + param_counts["lm_head"]
        config.derived_num_scaling_params = scaling_params

        # FLOPs per token
        config.derived_flops_per_token = model.estimate_flops()

        # Step 3: Compute target tokens (Chinchilla-style)
        target_tokens = int(config.target_param_data_ratio * scaling_params)
        config.derived_target_tokens = target_tokens

        # Step 4: Reference model (d12) calibration
        ref_dim_base = cls.REFERENCE_DEPTH * aspect_ratio
        ref_dim = ((ref_dim_base + head_dim - 1) // head_dim) * head_dim
        ref_heads = ref_dim // head_dim
        ref_config = GPTConfig(
            sequence_len=config.max_seq_len,
            vocab_size=vocab_size,
            n_layer=cls.REFERENCE_DEPTH,
            n_head=ref_heads,
            n_kv_head=ref_heads,
            n_embd=ref_dim,
            window_pattern=config.window_pattern,
        )
        with torch.device("meta"):
            ref_model = GPT(ref_config)
        ref_param_counts = ref_model.num_scaling_params()
        d_ref_scaling_params = ref_param_counts["transformer_matrices"] + ref_param_counts["lm_head"]
        D_REF = config.target_param_data_ratio * d_ref_scaling_params
        config.derived_d_ref_scaling_params = d_ref_scaling_params

        # Step 5: Auto-compute batch size (Power Lines: B_opt ∝ D^0.383)
        if config.total_batch_size > 0:
            total_batch_size = config.total_batch_size
        else:
            batch_size_ratio = target_tokens / D_REF
            predicted_batch_size = cls.B_REF * batch_size_ratio ** 0.383
            total_batch_size = 2 ** round(math.log2(predicted_batch_size))
        config.derived_total_batch_size = total_batch_size

        # Step 6: Learning rate scaling (sqrt rule: η ∝ √(B/B_ref))
        batch_ratio = total_batch_size / cls.B_REF
        batch_lr_scale = batch_ratio ** 0.5 if batch_ratio != 1.0 else 1.0
        config.derived_batch_lr_scale = batch_lr_scale

        # Step 7: Weight decay scaling (T_epoch framework: λ = λ_ref * √(B/B_ref) * (D_ref/D))
        weight_decay_scaled = config.weight_decay * math.sqrt(total_batch_size / cls.B_REF) * (D_REF / target_tokens)
        config.derived_weight_decay_scaled = weight_decay_scaled

        # Step 8: Number of iterations
        if config.num_iterations > 0:
            num_iters = config.num_iterations
        elif config.target_flops > 0:
            num_iters = round(config.target_flops / (config.derived_flops_per_token * total_batch_size))
        elif config.target_param_data_ratio > 0:
            num_iters = target_tokens // total_batch_size
        else:
            raise ValueError("No training horizon specified: set num_iterations, target_flops, or target_param_data_ratio")
        config.derived_num_iterations = num_iters
        config.derived_total_tokens = total_batch_size * num_iters

        # Step 9: Gradient accumulation steps
        tokens_per_fwdbwd = config.device_batch_size * config.max_seq_len
        # Note: this is per-rank; actual world_size is unknown at config time
        # We store per-rank value; the training script multiplies by world_size
        config.derived_grad_accum_steps = tokens_per_fwdbwd  # placeholder, actual computed in training script

        # Clean up meta device models
        del model, ref_model

        return config

    @classmethod
    def compute_model_dim(cls, depth, aspect_ratio=64, head_dim=128):
        """Quick utility: compute model_dim without building a model."""
        base_dim = depth * aspect_ratio
        return ((base_dim + head_dim - 1) // head_dim) * head_dim

    @classmethod
    def compute_num_heads(cls, depth, aspect_ratio=64, head_dim=128):
        """Quick utility: compute num_heads without building a model."""
        model_dim = cls.compute_model_dim(depth, aspect_ratio, head_dim)
        return model_dim // head_dim


def load_config(config_path=None, args=None, vocab_size=32768):
    """
    Convenience function: load config from YAML and/or argparse, with proper precedence.

    Priority: CLI args > YAML file > defaults

    Args:
        config_path: Optional path to YAML config file
        args: Optional argparse.Namespace
        vocab_size: Vocabulary size

    Returns:
        TrainingConfig with all derived fields computed
    """
    if config_path and args:
        # Both YAML and CLI: load YAML, then override with CLI args
        yaml_overrides = _load_yaml(config_path)
        cli_overrides = _args_to_dict(args)
        merged = {**yaml_overrides, **cli_overrides}
        depth = merged.pop("depth", 20)
        if "vocab_size" in merged:
            vocab_size = merged.pop("vocab_size")
        return ConfigFactory.from_depth(depth, vocab_size=vocab_size, **merged)
    elif config_path:
        return ConfigFactory.from_yaml(config_path, vocab_size=vocab_size)
    elif args:
        return ConfigFactory.from_argparse(args, vocab_size=vocab_size)
    else:
        raise ValueError("Must provide at least one of config_path or args")


def _load_yaml(path):
    """Load YAML file and return as dict."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required. Install with: pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _args_to_dict(args):
    """Convert argparse namespace to dict, filtering out None and default-sentinel values."""
    d = {}
    arg_map = {
        "depth": "depth", "aspect_ratio": "aspect_ratio", "head_dim": "head_dim",
        "max_seq_len": "max_seq_len", "window_pattern": "window_pattern",
        "num_iterations": "num_iterations", "target_flops": "target_flops",
        "target_param_data_ratio": "target_param_data_ratio",
        "device_batch_size": "device_batch_size", "total_batch_size": "total_batch_size",
        "embedding_lr": "embedding_lr", "unembedding_lr": "unembedding_lr",
        "matrix_lr": "matrix_lr", "weight_decay": "weight_decay", "scalar_lr": "scalar_lr",
        "warmup_steps": "warmup_steps", "warmdown_ratio": "warmdown_ratio",
        "final_lr_frac": "final_lr_frac", "fp8": "fp8", "fp8_recipe": "fp8_recipe",
        "device_type": "device_type", "run": "run",
        "resume_from_step": "resume_from_step", "model_tag": "model_tag",
        "eval_every": "eval_every", "eval_tokens": "eval_tokens",
        "core_metric_every": "core_metric_every",
        "core_metric_max_per_task": "core_metric_max_per_task",
        "sample_every": "sample_every", "save_every": "save_every",
    }
    for arg_key, config_key in arg_map.items():
        if hasattr(args, arg_key):
            val = getattr(args, arg_key)
            if val is not None:
                d[config_key] = val
    return d
