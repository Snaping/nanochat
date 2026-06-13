"""
Backward compatibility shim.

The GPT model has been moved to nanochat.models.gpt.
This module re-exports all symbols for backward compatibility with existing imports.
"""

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

__all__ = [
    "GPT", "GPTConfig", "Linear", "Block", "MLP",
    "CausalSelfAttention", "norm", "has_ve", "apply_rotary_emb",
]
