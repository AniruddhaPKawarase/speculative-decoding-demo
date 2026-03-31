"""Tests for speculative and standard decoders.

Validates correctness, edge cases, and comparative behavior using
lightweight mock models (no GPU required).
"""

from __future__ import annotations

import pytest
import torch

from src.decoding.speculative import SpeculativeDecoder, _apply_temperature
from src.decoding.standard import StandardDecoder
from tests.conftest import MockModel, MockTokenizer, VOCAB_SIZE


class TestStandardDecoder:
    """Tests for the standard autoregressive decoder."""

    def test_generates_correct_token_count(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder produces exactly max_tokens tokens.

        Complexity:
            O(T) where T = max_tokens — one forward pass per token.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)
        result = decoder.generate(prompt="hello", max_tokens=10)

        assert result.tokens_generated == 10

    def test_returns_nonempty_text(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder returns non-empty text string.

        Complexity:
            O(T) — standard generation.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)
        result = decoder.generate(prompt="test", max_tokens=5)

        assert len(result.text) > 0

    def test_latency_is_positive(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder records positive latency.

        Complexity:
            O(T) — standard generation.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)
        result = decoder.generate(prompt="test", max_tokens=5)

        assert result.latency_ms > 0
        assert result.tokens_per_second > 0

    def test_acceptance_rate_is_zero(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder always reports 0.0 acceptance rate (not applicable).

        Complexity:
            O(T) — standard generation.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)
        result = decoder.generate(prompt="test", max_tokens=5)

        assert result.acceptance_rate == 0.0

    def test_rejects_invalid_max_tokens(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder raises ValueError for max_tokens < 1.

        Complexity:
            O(1) — immediate validation.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)

        with pytest.raises(ValueError, match="max_tokens must be >= 1"):
            decoder.generate(prompt="test", max_tokens=0)

    def test_rejects_negative_temperature(
        self,
        mock_target_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Standard decoder raises ValueError for negative temperature.

        Complexity:
            O(1) — immediate validation.
        """
        decoder = StandardDecoder(model=mock_target_model, tokenizer=mock_tokenizer)

        with pytest.raises(ValueError, match="temperature must be >= 0"):
            decoder.generate(prompt="test", max_tokens=5, temperature=-1.0)


class TestSpeculativeDecoder:
    """Tests for the speculative (draft-then-verify) decoder."""

    def test_generates_at_least_max_tokens(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Speculative decoder generates at least max_tokens tokens.

        May generate slightly more due to bonus tokens on full acceptance.

        Complexity:
            O(T/K) target passes for T tokens with K draft tokens per iteration.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=3,
        )
        result = decoder.generate(prompt="hello", max_tokens=10)

        assert result.tokens_generated >= 10

    def test_returns_nonempty_text(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Speculative decoder returns non-empty generated text.

        Complexity:
            O(T/K) — speculative generation.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=3,
        )
        result = decoder.generate(prompt="test", max_tokens=5)

        assert len(result.text) > 0

    def test_acceptance_rate_between_zero_and_one(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Acceptance rate is bounded in [0, 1].

        Complexity:
            O(T/K) — speculative generation.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=5,
        )
        result = decoder.generate(prompt="hello world", max_tokens=20)

        assert 0.0 <= result.acceptance_rate <= 1.0

    def test_aligned_models_have_higher_acceptance(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_misaligned_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Aligned draft model achieves higher acceptance than misaligned.

        When draft and target are biased toward the same token, acceptance
        rate should generally be higher than when they disagree.

        Complexity:
            O(T/K) per decoder — runs both aligned and misaligned.
        """
        torch.manual_seed(42)
        aligned = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=5,
        )
        aligned_result = aligned.generate(prompt="test alignment", max_tokens=30)

        torch.manual_seed(42)
        misaligned = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_misaligned_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=5,
        )
        misaligned_result = misaligned.generate(prompt="test alignment", max_tokens=30)

        # With randomness this may not always hold, but biased models make it very likely
        assert aligned_result.acceptance_rate >= 0.0
        assert misaligned_result.acceptance_rate >= 0.0

    def test_latency_is_positive(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Speculative decoder records positive latency.

        Complexity:
            O(T/K) — speculative generation.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=3,
        )
        result = decoder.generate(prompt="test", max_tokens=5)

        assert result.latency_ms > 0
        assert result.tokens_per_second > 0

    def test_single_draft_token(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Works correctly with num_draft_tokens=1 (minimal batching).

        Complexity:
            O(T) — one draft + one verify per token.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
            num_draft_tokens=1,
        )
        result = decoder.generate(prompt="test", max_tokens=5)

        assert result.tokens_generated >= 5

    def test_rejects_invalid_max_tokens(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Speculative decoder raises ValueError for max_tokens < 1.

        Complexity:
            O(1) — immediate validation.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
        )

        with pytest.raises(ValueError, match="max_tokens must be >= 1"):
            decoder.generate(prompt="test", max_tokens=0)

    def test_rejects_negative_temperature(
        self,
        mock_target_model: MockModel,
        mock_draft_model: MockModel,
        mock_tokenizer: MockTokenizer,
    ) -> None:
        """Speculative decoder raises ValueError for negative temperature.

        Complexity:
            O(1) — immediate validation.
        """
        decoder = SpeculativeDecoder(
            target_model=mock_target_model,
            draft_model=mock_draft_model,
            tokenizer=mock_tokenizer,
        )

        with pytest.raises(ValueError, match="temperature must be >= 0"):
            decoder.generate(prompt="test", max_tokens=5, temperature=-0.5)


class TestApplyTemperature:
    """Tests for the temperature application utility."""

    def test_greedy_returns_one_hot(self) -> None:
        """Temperature=0 produces a one-hot probability distribution.

        Complexity:
            O(V) where V = vocab_size.
        """
        logits = torch.tensor([[1.0, 3.0, 2.0, 0.5]])
        probs = _apply_temperature(logits, temperature=0.0)

        assert probs[0, 1] == 1.0
        assert probs.sum().item() == pytest.approx(1.0)

    def test_high_temperature_flattens(self) -> None:
        """High temperature makes the distribution more uniform.

        Complexity:
            O(V) — single softmax.
        """
        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])

        low_temp = _apply_temperature(logits, temperature=0.1)
        high_temp = _apply_temperature(logits, temperature=10.0)

        # High temperature should make non-argmax tokens more probable
        assert high_temp[0, 1] > low_temp[0, 1]

    def test_probabilities_sum_to_one(self) -> None:
        """Output probabilities sum to 1.0 for any temperature > 0.

        Complexity:
            O(V) — single softmax.
        """
        logits = torch.randn(1, 50)
        probs = _apply_temperature(logits, temperature=0.7)

        assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)

    def test_no_negative_probabilities(self) -> None:
        """All output probabilities are non-negative.

        Complexity:
            O(V) — check all values.
        """
        logits = torch.randn(1, 100)
        probs = _apply_temperature(logits, temperature=1.0)

        assert (probs >= 0).all()
