"""
nanochat.data — Unified data-processing pipeline for nanochat.

This package provides a clean import surface for the three main
data-related concerns:

* **Downloading** the pretraining parquet shards
  (:mod:`nanochat.data.downloader`)
* **Tokenizing** text — loading, training, and byte-length utilities
  (:mod:`nanochat.data.tokenizer`)
* **Loading** tokenized batches for distributed pretraining
  (:mod:`nanochat.data.dataloader`)

Usage::

    # Import individual sub-modules (avoids loading unnecessary deps)
    from nanochat.data.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.data.downloader import download_shards

    # Or use the unified API (requires all deps including rustbpe)
    from nanochat.data import get_tokenizer, download_shards

Note: The original modules (``nanochat.dataset``, ``nanochat.tokenizer``,
``nanochat.dataloader``) remain untouched for backward compatibility.
"""

# Re-export dataloader (no tokenizer dependency, always works)
from nanochat.data.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)

# Re-export downloader constants (no tokenizer dependency)
from nanochat.data.downloader import (
    BASE_URL,
    MAX_SHARD,
    DATA_DIR,
    index_to_filename,
    download_single_file,
    download_shards,
    list_parquet_files,
    parquet_iter_batched,
)

# Lazy-import tokenizer symbols to avoid rustbpe dependency at package level
def __getattr__(name):
    """Lazy-load tokenizer symbols on first access."""
    _tokenizer_exports = {
        "SPECIAL_TOKENS", "SPLIT_PATTERN", "get_tokenizer", "get_token_bytes",
        "train_tokenizer", "compute_token_bytes", "RustBPETokenizer",
        "HuggingFaceTokenizer",
    }
    if name in _tokenizer_exports:
        from nanochat.data import tokenizer as _tok_mod
        return getattr(_tok_mod, name)
    raise AttributeError(f"module 'nanochat.data' has no attribute {name!r}")


__all__ = [
    # downloader
    "BASE_URL", "MAX_SHARD", "DATA_DIR", "index_to_filename",
    "download_single_file", "download_shards", "list_parquet_files",
    "parquet_iter_batched",
    # tokenizer (lazy)
    "SPECIAL_TOKENS", "SPLIT_PATTERN", "get_tokenizer", "get_token_bytes",
    "train_tokenizer", "compute_token_bytes", "RustBPETokenizer",
    "HuggingFaceTokenizer",
    # dataloader
    "tokenizing_distributed_data_loader_bos_bestfit",
    "tokenizing_distributed_data_loader_with_state_bos_bestfit",
]
