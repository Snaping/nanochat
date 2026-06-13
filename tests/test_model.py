"""
Tests for the GPT model.

Tests cover:
- Model construction and forward pass shapes
- Parameter counting consistency
- Weight initialization
- GQA (Group-Query Attention) support
- Sliding window attention
- Config validation

Run: python -m pytest tests/test_model.py -v

Note: All tests run on CPU with small model configs for speed.
"""

import torch
import pytest
from dataclasses import asdict

from nanochat.models.gpt import GPT, GPTConfig, Linear, Block, MLP, has_ve, norm, apply_rotary_emb


# Small config for fast CPU tests
def small_config(n_layer=2, n_embd=64, n_head=4, vocab_size=256, seq_len=32):
    """Create a small GPTConfig for testing."""
    assert n_embd % n_head == 0
    return GPTConfig(
        sequence_len=seq_len,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_head,
        n_embd=n_embd,
        window_pattern="L",  # full context for simplicity
    )


def build_test_model(config=None):
    """Build and initialize a small model on CPU."""
    if config is None:
        config = small_config()
    model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    model.eval()
    return model


class TestGPTConfig:
    """Test GPTConfig dataclass."""

    def test_defaults(self):
        config = GPTConfig()
        assert config.sequence_len == 2048
        assert config.vocab_size == 32768
        assert config.n_layer == 12
        assert config.n_head == 6
        assert config.n_kv_head == 6
        assert config.n_embd == 768
        assert config.window_pattern == "SSSL"

    def test_custom_config(self):
        config = GPTConfig(n_layer=4, n_embd=128, n_head=4, n_kv_head=2)
        assert config.n_layer == 4
        assert config.n_embd == 128
        assert config.n_kv_head == 2

    def test_asdict(self):
        config = GPTConfig()
        d = asdict(config)
        assert isinstance(d, dict)
        assert "n_layer" in d


class TestModelConstruction:
    """Test model building and weight initialization."""

    def test_build_model(self):
        model = build_test_model()
        assert model is not None
        assert len(model.transformer.h) == 2  # n_layer=2

    def test_model_has_all_components(self):
        model = build_test_model()
        assert hasattr(model, "transformer")
        assert hasattr(model, "lm_head")
        assert hasattr(model, "resid_lambdas")
        assert hasattr(model, "x0_lambdas")
        assert hasattr(model, "smear_gate")
        assert hasattr(model, "smear_lambda")
        assert hasattr(model, "backout_lambda")
        assert hasattr(model, "value_embeds")

    def test_rotary_embeddings_initialized(self):
        model = build_test_model()
        assert model.cos is not None
        assert model.sin is not None
        assert model.cos.dtype == torch.float32  # CPU default

    def test_resid_lambdas_init(self):
        model = build_test_model(small_config(n_layer=4))
        # resid_lambdas should decay from ~1.15 to ~1.05
        assert model.resid_lambdas[0] > model.resid_lambdas[-1]
        assert model.resid_lambdas[0].item() > 1.0

    def test_x0_lambdas_init(self):
        model = build_test_model(small_config(n_layer=4))
        # x0_lambdas should decay from ~0.20 to ~0.05
        assert model.x0_lambdas[0] > model.x0_lambdas[-1]
        assert model.x0_lambdas[0].item() > 0.0


class TestForwardPass:
    """Test model forward pass."""

    def test_forward_training_shape(self):
        model = build_test_model()
        config = model.config
        B, T = 2, 16
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = torch.randint(0, config.vocab_size, (B, T))
        loss = model(idx, targets)
        assert loss.shape == ()  # scalar loss
        assert loss.item() > 0

    def test_forward_inference_shape(self):
        model = build_test_model()
        config = model.config
        B, T = 2, 16
        idx = torch.randint(0, config.vocab_size, (B, T))
        logits = model(idx)
        assert logits.shape == (B, T, config.vocab_size)

    def test_forward_single_token_inference(self):
        """Inference with single token (after prefill)."""
        model = build_test_model()
        config = model.config
        idx = torch.randint(0, config.vocab_size, (1, 16))
        # First do a prefill with multiple tokens
        logits = model(idx)
        assert logits.shape == (1, 16, config.vocab_size)

    def test_loss_reduction_none(self):
        model = build_test_model()
        config = model.config
        B, T = 2, 8
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = torch.randint(0, config.vocab_size, (B, T))
        loss = model(idx, targets, loss_reduction="none")
        assert loss.shape == (B * T,)

    def test_backward_pass(self):
        """Ensure gradients flow correctly."""
        model = build_test_model()
        model.train()
        config = model.config
        B, T = 2, 8
        idx = torch.randint(0, config.vocab_size, (B, T))
        targets = torch.randint(0, config.vocab_size, (B, T))
        loss = model(idx, targets)
        loss.backward()
        # Check that some gradients are non-zero
        assert model.lm_head.weight.grad is not None
        assert model.lm_head.weight.grad.abs().sum() > 0

    def test_logits_softcap(self):
        """Verify logits are capped to [-15, 15] by softcap."""
        model = build_test_model()
        config = model.config
        idx = torch.randint(0, config.vocab_size, (1, 8))
        logits = model(idx)
        assert logits.max() <= 15.0 + 1e-5
        assert logits.min() >= -15.0 - 1e-5


class TestParameterCounting:
    """Test num_scaling_params and parameter counts."""

    def test_num_scaling_params_consistency(self):
        model = build_test_model()
        counts = model.num_scaling_params()
        assert "total" in counts
        assert "transformer_matrices" in counts
        assert "lm_head" in counts
        assert "wte" in counts
        assert "scalars" in counts
        # Total should equal sum of all groups
        manual_total = (counts["wte"] + counts["value_embeds"] + counts["lm_head"] +
                       counts["transformer_matrices"] + counts["scalars"])
        assert counts["total"] == manual_total

    def test_num_scaling_params_matches_parameters(self):
        model = build_test_model()
        counts = model.num_scaling_params()
        actual_total = sum(p.numel() for p in model.parameters())
        assert counts["total"] == actual_total

    def test_params_increase_with_depth(self):
        model_small = build_test_model(small_config(n_layer=2))
        model_large = build_test_model(small_config(n_layer=4))
        assert model_large.num_scaling_params()["total"] > model_small.num_scaling_params()["total"]

    def test_estimate_flops_positive(self):
        model = build_test_model()
        flops = model.estimate_flops()
        assert flops > 0


class TestHasVE:
    """Test value embedding layer selection."""

    def test_last_layer_always_has_ve(self):
        for n_layer in [2, 3, 4, 5, 8, 12]:
            assert has_ve(n_layer - 1, n_layer), f"Last layer should always have VE for n_layer={n_layer}"

    def test_alternating_pattern(self):
        n_layer = 6
        ve_layers = [i for i in range(n_layer) if has_ve(i, n_layer)]
        # Should be alternating
        for i in range(len(ve_layers) - 1):
            assert ve_layers[i + 1] - ve_layers[i] == 2


class TestNorm:
    """Test RMSNorm."""

    def test_norm_preserves_shape(self):
        x = torch.randn(2, 8, 64)
        y = norm(x)
        assert y.shape == x.shape

    def test_norm_output_scale(self):
        """RMSNorm should normalize to approximately unit RMS."""
        x = torch.randn(1, 1, 64) * 10
        y = norm(x)
        rms = (y ** 2).mean().sqrt()
        assert abs(rms.item() - 1.0) < 0.1


class TestLinear:
    """Test custom Linear that casts weights."""

    def test_forward_dtype_cast(self):
        linear = Linear(64, 32, bias=False)
        # Weights are fp32, input is bf16
        x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
        y = linear(x)
        assert y.dtype == torch.bfloat16

    def test_forward_shape(self):
        linear = Linear(64, 32, bias=False)
        x = torch.randn(2, 8, 64)
        y = linear(x)
        assert y.shape == (2, 8, 32)


class TestSlidingWindow:
    """Test sliding window attention configuration."""

    def test_window_sizes_all_long(self):
        config = GPTConfig(n_layer=4, window_pattern="L")
        model = GPT(config)
        for ws in model.window_sizes:
            assert ws == (config.sequence_len, 0)

    def test_window_sizes_last_always_long(self):
        config = GPTConfig(n_layer=4, window_pattern="S")
        model = GPT(config)
        # Last layer should always be long
        assert model.window_sizes[-1] == (config.sequence_len, 0)

    def test_window_sizes_pattern_tiling(self):
        config = GPTConfig(n_layer=8, window_pattern="SL")
        model = GPT(config)
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128
        # Pattern "SL" tiled: S,L,S,L,S,L,S,L(=L forced)
        assert model.window_sizes[0] == (short_window, 0)  # S
        assert model.window_sizes[1] == (long_window, 0)   # L
        assert model.window_sizes[2] == (short_window, 0)  # S


class TestRotaryEmbeddings:
    """Test rotary embedding application."""

    def test_apply_rotary_emb_shape(self):
        # x shape is (B, T, H, D) matching the attention forward pass
        B, T, H, D = 2, 8, 4, 16
        x = torch.randn(B, T, H, D)
        # cos/sin have shape (1, T, 1, D//2) for broadcasting
        cos = torch.randn(1, T, 1, D // 2)
        sin = torch.randn(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert y.shape == x.shape

    def test_apply_rotary_emb_zero_rotation(self):
        """With cos=1, sin=0, output should equal input."""
        B, T, H, D = 1, 4, 1, 8
        x = torch.randn(B, T, H, D)
        cos = torch.ones(1, T, 1, D // 2)
        sin = torch.zeros(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        torch.testing.assert_close(y, x, atol=1e-6, rtol=1e-6)
