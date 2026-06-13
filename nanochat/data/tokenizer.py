"""
Tokenizer utilities for nanochat.

This module re-exports the core tokenizer helpers from
:mod:`nanochat.tokenizer` and adds convenience functions for
**training** a tokenizer and **computing token byte lengths** —
logic that previously lived only inside ``scripts/tok_train.py``.

Typical usage::

    from nanochat.data.tokenizer import get_tokenizer, train_tokenizer

    # Load an already-trained tokenizer
    tok = get_tokenizer()

    # Or train a new one from scratch
    tok = train_tokenizer(vocab_size=32768, max_chars=2_000_000_000)
"""

import os
import time

import torch

# ---------------------------------------------------------------------------
# Re-exports from nanochat.tokenizer
# ---------------------------------------------------------------------------
from nanochat.tokenizer import (
    SPECIAL_TOKENS,
    SPLIT_PATTERN,
    get_tokenizer,
    get_token_bytes,
    RustBPETokenizer,
    HuggingFaceTokenizer,
)

# We also need the dataset iterator for training; import here to keep
# the import graph clean (the dataset module is lightweight).
from nanochat.dataset import parquets_iter_batched


def train_tokenizer(
    vocab_size: int = 32768,
    max_chars: int = 2_000_000_000,
    doc_cap: int = 10_000,
    save: bool = True,
) -> RustBPETokenizer:
    """Train a new BPE tokenizer on the pretraining dataset.

    This is the programmatic equivalent of running::

        python scripts/tok_train.py --vocab-size 32768 --max-chars 2000000000

    The function streams text from the parquet dataset, caps each
    document to *doc_cap* characters, and stops after *max_chars*
    characters have been seen.  It then trains a
    :class:`~nanochat.tokenizer.RustBPETokenizer` (rustbpe + tiktoken)
    and optionally saves it to disk.

    Args:
        vocab_size: Target vocabulary size (including special tokens).
        max_chars: Maximum number of characters to train on.
        doc_cap: Maximum characters per document (longer docs are
            truncated).
        save: If ``True``, persist the trained tokenizer (and the
            token-bytes cache) to the default tokenizer directory.

    Returns:
        The trained :class:`RustBPETokenizer`.
    """
    # -- Build the text iterator -------------------------------------------
    def text_iterator():
        nchars = 0
        for batch in parquets_iter_batched(split="train"):
            for doc in batch:
                doc_text = doc[:doc_cap] if len(doc) > doc_cap else doc
                nchars += len(doc_text)
                yield doc_text
                if nchars > max_chars:
                    return

    # -- Train -------------------------------------------------------------
    print(f"Training tokenizer: vocab_size={vocab_size:,}, "
          f"max_chars={max_chars:,}, doc_cap={doc_cap:,}")
    t0 = time.time()
    tokenizer = RustBPETokenizer.train_from_iterator(text_iterator(), vocab_size)
    train_time = time.time() - t0
    print(f"Training time: {train_time:.2f}s")

    # -- Sanity check ------------------------------------------------------
    test_text = (
        "Hello world! This is a test.\n"
        "Numbers: 123, 4567, 89\n"
        "Contractions: I'm, you're, it's\n"
        "Special chars: @#$%^&*()\n"
        "Unicode: \u4f60\u597d\u4e16\u754c \U0001f30d"
    )
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    assert decoded == test_text, "Tokenizer round-trip sanity check failed!"

    # -- Save --------------------------------------------------------------
    if save:
        from nanochat.common import get_base_dir
        base_dir = get_base_dir()
        tokenizer_dir = os.path.join(base_dir, "tokenizer")
        tokenizer.save(tokenizer_dir)

        # Also compute and cache token byte lengths
        token_bytes = compute_token_bytes(tokenizer)
        token_bytes_path = os.path.join(tokenizer_dir, "token_bytes.pt")
        with open(token_bytes_path, "wb") as f:
            torch.save(token_bytes, f)
        print(f"Saved token_bytes to {token_bytes_path}")

    return tokenizer


def compute_token_bytes(tokenizer) -> torch.Tensor:
    """Compute the UTF-8 byte length for every token in the vocabulary.

    Special tokens are assigned a byte length of **0** so that they
    are excluded from bits-per-byte calculations.  The resulting
    tensor is useful for reporting a vocabulary-size-invariant loss
    metric during evaluation.

    Args:
        tokenizer: A trained tokenizer that exposes
            ``get_vocab_size()``, ``get_special_tokens()``, and
            ``decode([id])``.

    Returns:
        A 1-D ``torch.int32`` tensor of length ``vocab_size`` where
        entry *i* is the number of UTF-8 bytes of token *i* (or 0
        for special tokens).
    """
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(tokenizer.get_special_tokens())

    token_bytes = []
    for token_id in range(vocab_size):
        token_str = tokenizer.decode([token_id])
        if token_str in special_set:
            token_bytes.append(0)
        else:
            token_bytes.append(len(token_str.encode("utf-8")))

    return torch.tensor(token_bytes, dtype=torch.int32, device="cpu")
