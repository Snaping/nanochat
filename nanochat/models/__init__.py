"""
Model package for nanochat.

Provides:
- GPT model implementation (from models/gpt.py)
- Model registry with presets (from models/registry.py)
- Abstract base class for model variants (from models/base.py)

Usage:
    from nanochat.models import GPT, GPTConfig
    from nanochat.models import get_model, list_presets
"""

# Core model classes (re-exported for convenience)
from nanochat.models.gpt import (
    GPT,
    GPTConfig,
    Linear,
    Block,
    MLP,
    CausalSelfAttention,
    norm,
    has_ve,
    apply_rotary_emb,
)

# Registry and presets
from nanochat.models.registry import (
    get_model,
    list_presets,
    register_model,
    PRESETS,
)

# Base class for future variants
from nanochat.models.base import BaseModel

__all__ = [
    # Model
    "GPT", "GPTConfig", "Linear", "Block", "MLP", "CausalSelfAttention",
    "norm", "has_ve", "apply_rotary_emb",
    # Registry
    "get_model", "list_presets", "register_model", "PRESETS",
    # Base
    "BaseModel",
]
