"""
Model registry for nanochat.

Provides preset configurations and a factory for creating models by name.

Usage:
    from nanochat.models.registry import get_model, list_presets

    # Create a model from a preset
    model, config = get_model("medium", vocab_size=32768)

    # List available presets
    print(list_presets())
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional


# Model presets: name → {depth, aspect_ratio, description}
PRESETS: Dict[str, Dict[str, Any]] = {
    "nano": {
        "depth": 4,
        "aspect_ratio": 32,
        "description": "~2M params, for quick testing",
    },
    "small": {
        "depth": 8,
        "aspect_ratio": 64,
        "description": "~8M params, lightweight experiments",
    },
    "medium": {
        "depth": 12,
        "aspect_ratio": 64,
        "description": "~19M params, reference model (d12)",
    },
    "large": {
        "depth": 20,
        "aspect_ratio": 64,
        "description": "~53M params, default training size",
    },
    "xlarge": {
        "depth": 32,
        "aspect_ratio": 64,
        "description": "~130M params, larger experiments",
    },
}

# Registry for custom model builders
_MODEL_REGISTRY = {}


def register_model(name):
    """Decorator to register a custom model builder function.

    Usage:
        @register_model("my_model")
        def build_my_model(vocab_size, **kwargs):
            config = GPTConfig(vocab_size=vocab_size, ...)
            return GPT(config), config
    """
    def decorator(fn):
        _MODEL_REGISTRY[name] = fn
        return fn
    return decorator


def get_model(name, vocab_size=32768, device="meta", **overrides):
    """
    Create a model from a preset name or registered builder.

    Args:
        name: Preset name (e.g., "nano", "small", "medium") or registered model name
        vocab_size: Vocabulary size
        device: Device to create model on ("meta" for parameter counting only)
        **overrides: Override any GPTConfig field

    Returns:
        (model, config) tuple
    """
    import torch
    from nanochat.models.gpt import GPT, GPTConfig

    # Check custom registry first
    if name in _MODEL_REGISTRY:
        return _MODEL_REGISTRY[name](vocab_size=vocab_size, device=device, **overrides)

    # Check presets
    if name not in PRESETS:
        available = ", ".join(list(PRESETS.keys()) + list(_MODEL_REGISTRY.keys()))
        raise ValueError(f"Unknown model '{name}'. Available: {available}")

    preset = PRESETS[name]
    depth = preset["depth"]
    aspect_ratio = preset.get("aspect_ratio", 64)
    head_dim = overrides.pop("head_dim", 128)

    # Compute model dimensions
    base_dim = depth * aspect_ratio
    model_dim = ((base_dim + head_dim - 1) // head_dim) * head_dim
    num_heads = model_dim // head_dim

    # Build GPTConfig
    config_kwargs = {
        "sequence_len": overrides.pop("max_seq_len", 2048),
        "vocab_size": vocab_size,
        "n_layer": depth,
        "n_head": num_heads,
        "n_kv_head": num_heads,
        "n_embd": model_dim,
        "window_pattern": overrides.pop("window_pattern", "SSSL"),
    }
    config_kwargs.update(overrides)
    config = GPTConfig(**config_kwargs)

    # Build model
    with torch.device(device):
        model = GPT(config)

    return model, config


def list_presets():
    """Return a formatted table of available model presets."""
    lines = []
    lines.append(f"{'Name':<10} {'Depth':>6} {'Dim':>6} {'Heads':>6} {'Description'}")
    lines.append("-" * 60)
    for name, preset in PRESETS.items():
        depth = preset["depth"]
        ar = preset.get("aspect_ratio", 64)
        hd = 128
        dim = ((depth * ar + hd - 1) // hd) * hd
        heads = dim // hd
        desc = preset.get("description", "")
        lines.append(f"{name:<10} {depth:>6} {dim:>6} {heads:>6} {desc}")
    if _MODEL_REGISTRY:
        lines.append("")
        lines.append("Custom registered models:")
        for name in _MODEL_REGISTRY:
            lines.append(f"  - {name}")
    return "\n".join(lines)
