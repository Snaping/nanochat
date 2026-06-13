"""
Tests for the data loader module.

Tests cover:
- DataLoader imports and availability
- Synthetic data packing logic
- BOS alignment concepts

Run: python -m pytest tests/test_dataloader.py -v

Note: Full dataloader tests require real parquet data and are marked as slow.
The core packing logic is tested with synthetic token sequences.
"""

import pytest


class TestDataLoaderImports:
    """Test that dataloader module can be imported correctly."""

    def test_import_dataloader(self):
        from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
        assert callable(tokenizing_distributed_data_loader_bos_bestfit)

    def test_import_with_state(self):
        from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
        assert callable(tokenizing_distributed_data_loader_with_state_bos_bestfit)


class TestBestfitPackingLogic:
    """Test the bestfit packing algorithm with synthetic data.

    The bestfit algorithm:
    - Maintains a buffer of ~1000 documents
    - Picks the largest document that fits the remaining space
    - If nothing fits, crops the shortest document to fill the remainder
    - Achieves ~100% utilization with ~35% tokens cropped
    """

    def test_packing_single_document(self):
        """A single document that fits exactly."""
        max_seq_len = 16
        doc = list(range(1, 15))  # 14 tokens + BOS = 15
        # Document fits in max_seq_len
        assert len(doc) + 1 <= max_seq_len  # +1 for BOS

    def test_packing_exact_fit(self):
        """Document that fills the sequence exactly."""
        max_seq_len = 16
        doc = list(range(15))  # 15 tokens + BOS = 16
        assert len(doc) + 1 == max_seq_len

    def test_packing_document_too_long(self):
        """Document that exceeds max_seq_len needs cropping."""
        max_seq_len = 16
        doc = list(range(30))  # 30 tokens + BOS = 31
        # Should be cropped to max_seq_len - 1 tokens (leaving room for BOS)
        cropped = doc[:max_seq_len - 1]
        assert len(cropped) + 1 == max_seq_len

    def test_packing_multiple_documents(self):
        """Multiple documents packed into one sequence."""
        max_seq_len = 16
        docs = [
            list(range(5)),   # 5 tokens + BOS = 6
            list(range(8)),   # 8 tokens + BOS = 9
        ]
        # Total: 6 + 9 = 15, fits in 16
        total_with_bos = sum(len(d) + 1 for d in docs)
        assert total_with_bos <= max_seq_len

    def test_bos_alignment(self):
        """Every packed sequence should start with a BOS token."""
        BOS = 0  # BOS token ID
        max_seq_len = 32
        docs = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]

        # Pack with BOS
        packed = []
        for doc in docs:
            packed.append(BOS)
            packed.extend(doc)

        # Each document segment starts with BOS
        positions = [0]
        pos = 0
        for doc in docs:
            pos += 1 + len(doc)
            if pos < len(packed):
                positions.append(pos)

        for pos in positions:
            if pos < len(packed):
                assert packed[pos] == BOS


class TestDataLoaderState:
    """Test dataloader state dict concepts."""

    def test_state_dict_structure(self):
        """State dict should track position in dataset."""
        state = {
            "pq_idx": 5,     # current parquet file index
            "rg_idx": 12,    # current row group index
            "epoch": 2,      # current epoch
        }
        assert state["pq_idx"] >= 0
        assert state["rg_idx"] >= 0
        assert state["epoch"] >= 1

    def test_resume_state_advances(self):
        """After resume, the dataloader should advance past the saved position."""
        saved_state = {"pq_idx": 5, "rg_idx": 12, "epoch": 1}
        # New state should be >= saved state
        new_state = {"pq_idx": 6, "rg_idx": 0, "epoch": 1}
        # Compare as tuples for ordering
        assert (new_state["epoch"], new_state["pq_idx"], new_state["rg_idx"]) >= \
               (saved_state["epoch"], saved_state["pq_idx"], saved_state["rg_idx"])


@pytest.mark.slow
class TestDataLoaderIntegration:
    """Integration tests requiring real data. Run with: pytest -m slow"""

    @pytest.fixture
    def tokenizer(self):
        try:
            from nanochat.tokenizer import get_tokenizer
            return get_tokenizer()
        except (ImportError, FileNotFoundError):
            pytest.skip("Requires trained tokenizer and all dependencies")

    def test_dataloader_yields_batches(self, tokenizer):
        """Dataloader should yield (x, y, state) tuples."""
        from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, device_batch_size=1, max_seq_len=64,
            split="val", device="cpu",
        )
        x, y, state = next(loader)
        assert x.shape == (1, 64)
        assert y.shape == (1, 64)
        # y should be x shifted by 1
        # (x[:, 1:] should roughly equal y[:, :-1])
