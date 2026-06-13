"""
Tests for the tokenizer module.

Tests cover:
- Tokenizer loading
- Encode/decode roundtrip
- Special tokens
- BOS token handling
- Token bytes computation

Run: python -m pytest tests/test_tokenizer.py -v

Note: Some tests require a trained tokenizer (tokenizer.pkl). Tests that need
the full tokenizer are marked with @pytest.mark.slow and will be skipped
if no tokenizer is available.
"""

import os
import pytest
import torch


def tokenizer_available():
    """Check if a trained tokenizer exists."""
    try:
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        return tok is not None
    except Exception:
        return False


needs_tokenizer = pytest.mark.skipif(
    not tokenizer_available(),
    reason="Requires trained tokenizer (run: python -m scripts.tok_train)"
)


class TestSpecialTokens:
    """Test special token definitions."""

    def test_special_tokens_list(self):
        from nanochat.tokenizer import SPECIAL_TOKENS
        assert isinstance(SPECIAL_TOKENS, list)
        assert len(SPECIAL_TOKENS) == 9
        assert "<|bos|>" in SPECIAL_TOKENS
        assert "<|user_start|>" in SPECIAL_TOKENS
        assert "<|assistant_end|>" in SPECIAL_TOKENS

    def test_split_pattern_defined(self):
        from nanochat.tokenizer import SPLIT_PATTERN
        assert isinstance(SPLIT_PATTERN, str)
        assert len(SPLIT_PATTERN) > 0


class TestHuggingFaceTokenizer:
    """Test HuggingFaceTokenizer wrapper."""

    def test_from_pretrained(self):
        """Test loading a pretrained tokenizer from HuggingFace."""
        from nanochat.tokenizer import HuggingFaceTokenizer
        tok = HuggingFaceTokenizer.from_pretrained("gpt2")
        assert tok is not None

    def test_encode_decode_roundtrip(self):
        from nanochat.tokenizer import HuggingFaceTokenizer
        tok = HuggingFaceTokenizer.from_pretrained("gpt2")
        text = "Hello, world! This is a test."
        tokens = tok.encode(text)
        decoded = tok.decode(tokens)
        assert decoded == text

    def test_vocab_size(self):
        from nanochat.tokenizer import HuggingFaceTokenizer
        tok = HuggingFaceTokenizer.from_pretrained("gpt2")
        vs = tok.get_vocab_size()
        assert vs > 0
        assert vs == 50257  # GPT-2 vocab size


@needs_tokenizer
class TestRustBPETokenizer:
    """Test RustBPETokenizer (requires trained tokenizer)."""

    def test_load_tokenizer(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        assert tok is not None

    def test_encode_string(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        tokens = tok.encode("Hello, world!")
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(t, int) for t in tokens)

    def test_decode_tokens(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        text = "Hello, world!"
        tokens = tok.encode(text)
        decoded = tok.decode(tokens)
        assert decoded == text

    def test_encode_with_prepend(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        tokens = tok.encode("Hello", prepend="<|bos|>")
        assert isinstance(tokens, list)
        # First token should be the BOS token
        bos_id = tok.encode_special("<|bos|>")
        assert tokens[0] == bos_id

    def test_encode_special_token(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        bos_id = tok.encode_special("<|bos|>")
        assert isinstance(bos_id, int)
        assert bos_id >= tok.get_vocab_size() - len(tok._special_tokens)

    def test_vocab_size_consistent(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        vs = tok.get_vocab_size()
        assert vs > 0
        # All encoded tokens should be < vocab_size (excluding special tokens)
        tokens = tok.encode("test")
        assert all(t < vs for t in tokens)

    def test_unicode_handling(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        text = "Hello \u4e16\u754c \U0001f600"
        tokens = tok.encode(text)
        decoded = tok.decode(tokens)
        assert decoded == text

    def test_empty_string(self):
        from nanochat.tokenizer import get_tokenizer
        tok = get_tokenizer()
        tokens = tok.encode("")
        assert isinstance(tokens, list)
        assert len(tokens) == 0


class TestTokenBytes:
    """Test token_bytes computation."""

    @needs_tokenizer
    def test_get_token_bytes(self):
        from nanochat.tokenizer import get_token_bytes
        tb = get_token_bytes(device="cpu")
        assert isinstance(tb, torch.Tensor)
        assert tb.ndim == 1
        assert tb.dtype in (torch.float32, torch.long, torch.int32)
