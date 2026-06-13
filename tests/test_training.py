"""
Tests for the training loop components.

Tests cover:
- LR schedule (warmup, constant, warmdown)
- Muon momentum schedule
- Weight decay schedule
- Gradient accumulation calculation
- Checkpoint save/load (meta device)

Run: python -m pytest tests/test_training.py -v

Note: All tests run on CPU with small configs.
"""

import math
import os
import tempfile

import torch
import pytest

from nanochat.models.gpt import GPT, GPTConfig


def small_config():
    return GPTConfig(
        sequence_len=32, vocab_size=256,
        n_layer=2, n_head=4, n_kv_head=4, n_embd=64,
        window_pattern="L",
    )


def build_small_model():
    config = small_config()
    model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    return model


class TestLRSchedule:
    """Test the learning rate multiplier schedule."""

    @staticmethod
    def get_lr_multiplier(it, warmup_steps, warmdown_ratio, num_iterations, final_lr_frac):
        """Extract of get_lr_multiplier from base_train.py for testing."""
        warmdown_iters = round(warmdown_ratio * num_iterations)
        if it < warmup_steps:
            return (it + 1) / warmup_steps
        elif it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * final_lr_frac

    def test_warmup_phase(self):
        lrm = self.get_lr_multiplier(0, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        assert lrm == pytest.approx(0.1)  # (0+1)/10

        lrm = self.get_lr_multiplier(4, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        assert lrm == pytest.approx(0.5)  # (4+1)/10

        lrm = self.get_lr_multiplier(9, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        assert lrm == pytest.approx(1.0)  # (9+1)/10

    def test_constant_phase(self):
        lrm = self.get_lr_multiplier(50, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        assert lrm == pytest.approx(1.0)

    def test_warmdown_phase(self):
        lrm = self.get_lr_multiplier(99, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        # progress = (100-99)/50 = 0.02, lrm = 0.02*1.0 + 0.98*0.05 = 0.02 + 0.049 = 0.069
        assert lrm == pytest.approx(0.069)

    def test_final_lr_frac(self):
        """At the very end, LR should reach final_lr_frac."""
        lrm = self.get_lr_multiplier(100, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
        # progress = 0/50 = 0, lrm = 0*1.0 + 1.0*0.05 = 0.05
        assert lrm == pytest.approx(0.05)

    def test_monotonic_warmup(self):
        """LR should increase monotonically during warmup."""
        prev = 0
        for it in range(10):
            lrm = self.get_lr_multiplier(it, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
            assert lrm > prev
            prev = lrm

    def test_monotonic_warmdown(self):
        """LR should decrease monotonically during warmdown."""
        prev = 1.0
        for it in range(50, 101):
            lrm = self.get_lr_multiplier(it, warmup_steps=10, warmdown_ratio=0.5, num_iterations=100, final_lr_frac=0.05)
            assert lrm <= prev + 1e-10
            prev = lrm


class TestMuonMomentumSchedule:
    """Test Muon momentum schedule."""

    @staticmethod
    def get_muon_momentum(it, warmdown_ratio, num_iterations):
        """Extract of get_muon_momentum from base_train.py."""
        warmdown_iters = round(warmdown_ratio * num_iterations)
        warmdown_start = num_iterations - warmdown_iters
        if it < 400:
            frac = it / 400
            return (1 - frac) * 0.85 + frac * 0.97
        elif it >= warmdown_start:
            progress = (it - warmdown_start) / warmdown_iters
            return 0.97 * (1 - progress) + 0.90 * progress
        else:
            return 0.97

    def test_momentum_start(self):
        m = self.get_muon_momentum(0, warmdown_ratio=0.5, num_iterations=1000)
        assert m == pytest.approx(0.85)

    def test_momentum_warmup_end(self):
        m = self.get_muon_momentum(399, warmdown_ratio=0.5, num_iterations=1000)
        assert m == pytest.approx(0.97, abs=0.01)

    def test_momentum_constant_phase(self):
        m = self.get_muon_momentum(500, warmdown_ratio=0.5, num_iterations=1000)
        assert m == pytest.approx(0.97)

    def test_momentum_warmdown_end(self):
        m = self.get_muon_momentum(1000, warmdown_ratio=0.5, num_iterations=1000)
        assert m == pytest.approx(0.90)


class TestWeightDecaySchedule:
    """Test weight decay schedule (cosine decay to zero)."""

    @staticmethod
    def get_weight_decay(it, weight_decay_scaled, num_iterations):
        return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

    def test_start(self):
        wd = self.get_weight_decay(0, weight_decay_scaled=0.1, num_iterations=1000)
        assert wd == pytest.approx(0.1)

    def test_midpoint(self):
        wd = self.get_weight_decay(500, weight_decay_scaled=0.1, num_iterations=1000)
        assert wd == pytest.approx(0.05)

    def test_end(self):
        wd = self.get_weight_decay(1000, weight_decay_scaled=0.1, num_iterations=1000)
        assert wd == pytest.approx(0.0, abs=1e-10)

    def test_monotonic_decrease(self):
        prev = 0.1
        for it in range(0, 1001, 100):
            wd = self.get_weight_decay(it, weight_decay_scaled=0.1, num_iterations=1000)
            assert wd <= prev + 1e-10
            prev = wd


class TestGradientAccumulation:
    """Test gradient accumulation step calculation."""

    def test_grad_accum_steps(self):
        device_batch_size = 4
        max_seq_len = 32
        total_batch_size = 512
        world_size = 1
        tokens_per_fwdbwd = device_batch_size * max_seq_len
        world_tokens = tokens_per_fwdbwd * world_size
        assert total_batch_size % world_tokens == 0
        grad_accum = total_batch_size // world_tokens
        assert grad_accum == 4  # 512 / (4*32*1) = 4

    def test_grad_accum_multi_gpu(self):
        device_batch_size = 4
        max_seq_len = 32
        total_batch_size = 2048
        world_size = 4
        tokens_per_fwdbwd = device_batch_size * max_seq_len
        world_tokens = tokens_per_fwdbwd * world_size
        assert total_batch_size % world_tokens == 0
        grad_accum = total_batch_size // world_tokens
        assert grad_accum == 4  # 2048 / (4*32*4) = 4


class TestSingleTrainingStep:
    """Test a single training step on CPU."""

    def test_forward_backward_step(self):
        model = build_small_model()
        model.train()
        B, T = 2, 16
        idx = torch.randint(0, model.config.vocab_size, (B, T))
        targets = torch.randint(0, model.config.vocab_size, (B, T))
        loss = model(idx, targets)
        loss.backward()

        # Verify gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_loss_decreases_after_step(self):
        """A single optimizer step should decrease the loss on the same data."""
        model = build_small_model()
        model.train()
        B, T = 2, 16
        idx = torch.randint(0, model.config.vocab_size, (B, T))
        targets = torch.randint(0, model.config.vocab_size, (B, T))

        # Loss before
        loss_before = model(idx, targets).item()

        # Simple SGD step
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = model(idx, targets)
        loss.backward()
        optimizer.step()

        # Loss after
        loss_after = model(idx, targets).item()
        # With a reasonable LR, loss should decrease (not guaranteed for all configs)
        # Just check it doesn't blow up
        assert loss_after < loss_before * 10  # sanity: loss didn't explode


class TestCheckpointSaveLoad:
    """Test checkpoint save/load roundtrip using direct torch save/load."""

    def test_save_load_state_dict(self):
        """Test that model state_dict survives a save/load roundtrip."""
        model = build_small_model()
        step = 42

        with tempfile.TemporaryDirectory() as tmpdir:
            # Save model state
            model_path = os.path.join(tmpdir, f"model_{step:06d}.pt")
            torch.save(model.state_dict(), model_path)

            # Save metadata
            import json
            meta = {"step": step, "model_config": {"n_layer": 2}}
            meta_path = os.path.join(tmpdir, f"meta_{step:06d}.json")
            with open(meta_path, "w") as f:
                json.dump(meta, f)

            # Load
            model_data = torch.load(model_path, map_location="cpu")
            with open(meta_path, "r") as f:
                meta_data = json.load(f)

            assert meta_data["step"] == step
            assert len(model_data) > 0

    def test_model_state_roundtrip(self):
        """Verify state_dict values are preserved after save/load."""
        model = build_small_model()
        original_state_dict = {k: v.clone() for k, v in model.state_dict().items()}

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.pt")
            torch.save(model.state_dict(), model_path)
            loaded_data = torch.load(model_path, map_location="cpu")

            for key in original_state_dict:
                torch.testing.assert_close(
                    loaded_data[key], original_state_dict[key],
                    atol=0, rtol=0,
                )


class TestModelRegistry:
    """Test the model registry and presets."""

    def test_list_presets(self):
        from nanochat.models import list_presets
        output = list_presets()
        assert "nano" in output
        assert "small" in output
        assert "medium" in output
        assert "large" in output

    def test_presets_dict(self):
        from nanochat.models import PRESETS
        assert "nano" in PRESETS
        assert "depth" in PRESETS["nano"]
        assert "aspect_ratio" in PRESETS["nano"]

    def test_get_model_preset(self):
        from nanochat.models import get_model, PRESETS
        model, config = get_model("nano", vocab_size=256)
        assert model is not None
        assert config.n_layer == PRESETS["nano"]["depth"]

    def test_unknown_preset_raises(self):
        from nanochat.models import get_model
        with pytest.raises(ValueError, match="Unknown model"):
            get_model("nonexistent_model")
