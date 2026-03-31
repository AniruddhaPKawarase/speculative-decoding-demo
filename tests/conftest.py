"""Shared test fixtures for speculative decoding tests.

Provides lightweight mock models and tokenizers that simulate
transformer behavior without requiring GPU or real model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch


VOCAB_SIZE = 100


@dataclass(frozen=True)
class MockModelOutput:
    """Immutable mock output matching HuggingFace model output structure.

    Attributes:
        logits: Tensor of shape (batch, seq_len, vocab_size).

    Complexity:
        O(1) — wrapper around a tensor.
    """

    logits: torch.Tensor


class MockModel:
    """Mock language model that returns deterministic logits.

    Produces logits where token ID = (input sequence length % vocab_size),
    making output predictable for testing.

    Attributes:
        device: The torch device this model runs on.
        _vocab_size: Vocabulary size for output logits.

    Complexity:
        __call__: O(B * S * V) to construct the output tensor,
        where B=batch, S=seq_len, V=vocab_size.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, bias_token: int | None = None) -> None:
        """Initialize the mock model.

        Args:
            vocab_size: Size of the output vocabulary.
            bias_token: If set, this token gets extra logit weight.

        Complexity:
            O(1) — stores parameters.
        """
        self._vocab_size = vocab_size
        self._bias_token = bias_token
        self.device = torch.device("cpu")

    def __call__(self, input_ids: torch.Tensor, **kwargs: Any) -> MockModelOutput:
        """Forward pass returning mock logits.

        Args:
            input_ids: Input token IDs, shape (batch, seq_len).
            **kwargs: Ignored additional arguments.

        Returns:
            MockModelOutput with logits shaped (batch, seq_len, vocab_size).

        Complexity:
            O(B * S * V) — constructs a full logits tensor.
        """
        batch_size, seq_len = input_ids.shape
        logits = torch.randn(batch_size, seq_len, self._vocab_size)

        # Add bias to make a specific token more likely
        if self._bias_token is not None:
            logits[:, :, self._bias_token] += 5.0

        return MockModelOutput(logits=logits)


class MockTokenizer:
    """Mock tokenizer with deterministic encode/decode.

    Maps characters to token IDs (ord % vocab_size) and back.

    Attributes:
        _vocab_size: Vocabulary size.

    Complexity:
        encode: O(N) where N = len(text).
        decode: O(N) where N = number of token IDs.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE) -> None:
        """Initialize the mock tokenizer.

        Args:
            vocab_size: Size of the vocabulary.

        Complexity:
            O(1) — stores parameter.
        """
        self._vocab_size = vocab_size

    def encode(self, text: str, return_tensors: str = "pt") -> torch.Tensor:
        """Encode text to token IDs.

        Args:
            text: Input string.
            return_tensors: Format flag (only "pt" supported).

        Returns:
            Token IDs as a tensor of shape (1, N).

        Complexity:
            O(N) where N = len(text).
        """
        ids = [ord(c) % self._vocab_size for c in text]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return torch.tensor([ids], dtype=torch.long)

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text.

        Args:
            token_ids: 1-D tensor of token IDs.
            skip_special_tokens: Ignored in mock.

        Returns:
            Decoded string (each ID mapped to a printable character).

        Complexity:
            O(N) where N = number of token IDs.
        """
        chars = [chr(tid.item() % 95 + 32) for tid in token_ids]
        return "".join(chars)


@pytest.fixture
def mock_tokenizer() -> MockTokenizer:
    """Provide a mock tokenizer instance.

    Returns:
        MockTokenizer with default vocab size.

    Complexity:
        O(1) — instantiation.
    """
    return MockTokenizer(vocab_size=VOCAB_SIZE)


@pytest.fixture
def mock_target_model() -> MockModel:
    """Provide a mock target model with bias toward token 42.

    Returns:
        MockModel that favors token 42.

    Complexity:
        O(1) — instantiation.
    """
    return MockModel(vocab_size=VOCAB_SIZE, bias_token=42)


@pytest.fixture
def mock_draft_model() -> MockModel:
    """Provide a mock draft model with bias toward token 42.

    Both draft and target are biased toward the same token to simulate
    high acceptance rates in speculative decoding.

    Returns:
        MockModel that favors token 42.

    Complexity:
        O(1) — instantiation.
    """
    return MockModel(vocab_size=VOCAB_SIZE, bias_token=42)


@pytest.fixture
def mock_misaligned_draft_model() -> MockModel:
    """Provide a mock draft model biased toward a DIFFERENT token.

    Used to test low-acceptance-rate scenarios where the draft model
    frequently disagrees with the target.

    Returns:
        MockModel that favors token 7 (misaligned with target's 42).

    Complexity:
        O(1) — instantiation.
    """
    return MockModel(vocab_size=VOCAB_SIZE, bias_token=7)
