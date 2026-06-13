"""
Tests for the ConfigFactory configuration system.

Tests cover:
- Auto-calculation cascade correctness
- Model dimension computation
- YAML config loading
- Override precedence (CLI > YAML > defaults)
- Edge cases

Run: python -m pytest tests/test_config.py -v
"""

import math
import os
import tempfile

import pytest


class TestConfigFactoryQuickUtils:
    """Test the quick utility methods that don't require building models."""

    def test_compute_model_dim_exact(self):
        """When depth*aspect_ratio is already a multiple of head_dim."""
        from nanochat.config import ConfigFactory
        # 12 * 64 = 768, which is 6 * 128 (exact multiple)
        dim = ConfigFactory.compute_model_dim(12, aspect_ratio=64, head_dim=128)
        assert dim == 768

    def test_compute_model_dim_rounds_up(self):
        """When depth*aspect_ratio is NOT a multiple of head_dim."""
        from nanochat.config import ConfigFactory
        # 7 * 64 = 448, rounded up to 512 (4 * 128)
        dim = ConfigFactory.compute_model_dim(7, aspect_ratio=64, head_dim=128)
        assert dim == 512

    def test_compute_model_dim_small_depth(self):
        """Very small depth."""
        from nanochat.config import ConfigFactory
        # 1 * 64 = 64, rounded up to 128
        dim = ConfigFactory.compute_model_dim(1, aspect_ratio=64, head_dim=128)
        assert dim == 128

    def test_compute_num_heads(self):
        from nanochat.config import ConfigFactory
        heads = ConfigFactory.compute_num_heads(12, aspect_ratio=64, head_dim=128)
        assert heads == 6  # 768 / 128 = 6

    def test_compute_num_heads_rounded(self):
        from nanochat.config import ConfigFactory
        heads = ConfigFactory.compute_num_heads(7, aspect_ratio=64, head_dim=128)
        assert heads == 4  # 512 / 128 = 4


class TestTrainingConfig:
    """Test TrainingConfig dataclass."""

    def test_default_values(self):
        from nanochat.config import TrainingConfig
        config = TrainingConfig()
        assert config.depth == 20
        assert config.aspect_ratio == 64
        assert config.head_dim == 128
        assert config.max_seq_len == 2048
        assert config.window_pattern == "SSSL"
        assert config.target_param_data_ratio == 12.0

    def test_to_dict(self):
        from nanochat.config import TrainingConfig
        config = TrainingConfig(depth=12)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d["depth"] == 12

    def test_user_config_dict_excludes_derived(self):
        from nanochat.config import TrainingConfig
        config = TrainingConfig(depth=12)
        config.derived_model_dim = 768
        user_d = config.user_config_dict()
        assert "derived_model_dim" not in user_d
        assert "depth" in user_d

    def test_derived_config_dict(self):
        from nanochat.config import TrainingConfig
        config = TrainingConfig()
        config.derived_model_dim = 1280
        derived_d = config.derived_config_dict()
        assert "derived_model_dim" in derived_d
        assert "depth" not in derived_d


class TestConfigFactoryFromDepth:
    """Test ConfigFactory.from_depth() auto-calculation cascade."""

    def test_basic_derived_dimensions(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12)
        assert config.derived_model_dim == 768  # 12*64=768, exact multiple of 128
        assert config.derived_num_heads == 6    # 768/128=6

    def test_derived_dimensions_depth20(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(20)
        assert config.derived_model_dim == 1280  # 20*64=1280, 10*128
        assert config.derived_num_heads == 10    # 1280/128=10

    def test_derived_params_positive(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12)
        assert config.derived_num_params > 0
        assert config.derived_num_scaling_params > 0
        assert config.derived_flops_per_token > 0

    def test_derived_params_increase_with_depth(self):
        from nanochat.config import ConfigFactory
        config_small = ConfigFactory.from_depth(8)
        config_large = ConfigFactory.from_depth(24)
        assert config_large.derived_num_params > config_small.derived_num_params
        assert config_large.derived_num_scaling_params > config_small.derived_num_scaling_params

    def test_derived_batch_size_power_of_2(self):
        from nanochat.config import ConfigFactory
        for depth in [4, 8, 12, 16, 20, 24, 32]:
            config = ConfigFactory.from_depth(depth)
            bs = config.derived_total_batch_size
            # Check it's a power of 2
            assert bs > 0 and (bs & (bs - 1)) == 0, f"batch_size {bs} is not a power of 2 for depth {depth}"

    def test_derived_iterations_positive(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12)
        assert config.derived_num_iterations > 0
        assert config.derived_total_tokens > 0

    def test_override_num_iterations(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12, num_iterations=100)
        assert config.derived_num_iterations == 100

    def test_override_total_batch_size(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12, total_batch_size=4096)
        assert config.derived_total_batch_size == 4096

    def test_batch_lr_scale(self):
        from nanochat.config import ConfigFactory
        # When batch_size == B_REF, lr_scale should be 1.0
        config = ConfigFactory.from_depth(12, total_batch_size=2**19)
        assert abs(config.derived_batch_lr_scale - 1.0) < 1e-6

    def test_batch_lr_scale_larger_batch(self):
        from nanochat.config import ConfigFactory
        # Larger batch → higher LR scale (sqrt rule)
        config = ConfigFactory.from_depth(12, total_batch_size=2**21)
        expected = (2**21 / 2**19) ** 0.5  # = sqrt(4) = 2.0
        assert abs(config.derived_batch_lr_scale - expected) < 1e-6

    def test_weight_decay_scaled(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(12)
        assert config.derived_weight_decay_scaled > 0
        assert config.derived_weight_decay_scaled < config.weight_decay * 2  # sanity

    def test_unknown_override_ignored(self):
        from nanochat.config import ConfigFactory
        # Should not raise, just warn
        config = ConfigFactory.from_depth(12, nonexistent_param=42)
        assert config.depth == 12

    def test_reference_depth_scaling_params(self):
        from nanochat.config import ConfigFactory
        config = ConfigFactory.from_depth(20)
        # d12 reference scaling params should be computed
        assert config.derived_d_ref_scaling_params > 0


class TestConfigFactoryFromYaml:
    """Test YAML config loading."""

    def test_load_yaml(self):
        import yaml
        from nanochat.config import ConfigFactory

        yaml_content = {"depth": 8, "aspect_ratio": 32, "max_seq_len": 512}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(yaml_content, f)
            f.flush()
            config = ConfigFactory.from_yaml(f.name)

        os.unlink(f.name)
        assert config.depth == 8
        assert config.aspect_ratio == 32
        assert config.max_seq_len == 512
        # Derived fields should be computed
        assert config.derived_model_dim > 0

    def test_yaml_with_cli_overrides(self):
        import yaml
        from nanochat.config import ConfigFactory

        yaml_content = {"depth": 8, "max_seq_len": 512}
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(yaml_content, f)
            f.flush()
            # CLI overrides depth from YAML
            config = ConfigFactory.from_yaml(f.name, depth=16)

        os.unlink(f.name)
        assert config.depth == 16  # CLI wins
        assert config.max_seq_len == 512  # from YAML

    def test_missing_yaml_raises(self):
        from nanochat.config import ConfigFactory
        with pytest.raises(FileNotFoundError):
            ConfigFactory.from_yaml("/nonexistent/path.yaml")


class TestLoadConfig:
    """Test the load_config convenience function."""

    def test_from_args_only(self):
        import argparse
        from nanochat.config import load_config

        args = argparse.Namespace(
            depth=12, aspect_ratio=64, head_dim=128, max_seq_len=2048,
            window_pattern="SSSL", num_iterations=100, target_flops=-1.0,
            target_param_data_ratio=12.0, device_batch_size=32, total_batch_size=-1,
            embedding_lr=0.3, unembedding_lr=0.008, matrix_lr=0.02,
            weight_decay=0.28, scalar_lr=0.5, warmup_steps=40,
            warmdown_ratio=0.65, final_lr_frac=0.05, fp8=False,
            fp8_recipe="tensorwise", device_type="", run="dummy",
            resume_from_step=-1, model_tag=None, eval_every=250,
            eval_tokens=80*524288, core_metric_every=2000,
            core_metric_max_per_task=500, sample_every=2000, save_every=-1,
        )
        config = load_config(args=args)
        assert config.depth == 12
        assert config.derived_num_iterations == 100

    def test_no_source_raises(self):
        from nanochat.config import load_config
        with pytest.raises(ValueError):
            load_config()
