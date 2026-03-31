"""Speculative decoding: draft-then-verify strategy for faster LLM inference.

The draft model proposes N candidate tokens autoregressively, then the target
model verifies all N candidates in a single batched forward pass.  Tokens are
accepted left-to-right via rejection sampling that preserves the target
distribution exactly.

References:
    Leviathan et al., "Fast Inference from Transformers via Speculative Decoding"
    (ICML 2023) — https://arxiv.org/abs/2211.17192
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Protocol

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface for decoding."""

    def encode(self, text: str, return_tensors: str = "pt") -> torch.Tensor: ...
    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str: ...


class ModelProtocol(Protocol):
    """Minimal model interface — must return logits given input_ids."""

    def __call__(self, input_ids: torch.Tensor) -> object: ...

    @property
    def device(self) -> torch.device: ...


@dataclass(frozen=True)
class DecodingResult:
    """Immutable result of a decoding run.

    Attributes:
        text: Generated text string.
        tokens_generated: Number of tokens produced.
        latency_ms: Wall-clock time in milliseconds.
        tokens_per_second: Throughput metric.
        acceptance_rate: Fraction of draft tokens accepted by the target model.

    Complexity:
        O(1) — construction and access are constant-time.
    """

    text: str
    tokens_generated: int
    latency_ms: float
    tokens_per_second: float
    acceptance_rate: float


@dataclass(frozen=True)
class _DraftProposal:
    """Immutable container for draft model output.

    Attributes:
        token_ids: Tensor of proposed token IDs, shape (K,).
        log_probs: Log-probabilities from the draft model for each proposed token, shape (K,).

    Complexity:
        O(1) — wrapper around existing tensors.
    """

    token_ids: torch.Tensor
    log_probs: torch.Tensor


@dataclass
class SpeculativeDecoder:
    """Speculative decoding engine.

    Uses a small draft model to propose candidate tokens and a large target
    model to verify them in batch.  The acceptance criterion uses rejection
    sampling so the output distribution is identical to the target model.

    Attributes:
        target_model: The large, accurate verifier model.
        draft_model: The small, fast proposer model.
        tokenizer: Shared tokenizer compatible with both models.
        num_draft_tokens: Number of tokens to draft per iteration (K).

    Complexity:
        - generate(): O(T/K) target forward passes for T total tokens,
          where K is the average number of accepted tokens per iteration.
          Each target pass processes K candidate tokens in parallel.
        - _draft_tokens(): O(K) sequential draft model forward passes.
        - _verify_tokens(): O(1) target model forward pass (batched over K tokens).
    """

    target_model: ModelProtocol
    draft_model: ModelProtocol
    tokenizer: TokenizerProtocol
    num_draft_tokens: int = 5
    _total_drafted: int = field(default=0, init=False, repr=False)
    _total_accepted: int = field(default=0, init=False, repr=False)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
    ) -> DecodingResult:
        """Generate text using speculative decoding.

        Args:
            prompt: Input text to continue from.
            max_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature. Values > 1.0 increase randomness.

        Returns:
            DecodingResult with generated text, timing, and acceptance metrics.

        Raises:
            ValueError: If max_tokens < 1 or temperature < 0.

        Complexity:
            O(T/K) target model forward passes where T = tokens generated,
            K = average accepted tokens per iteration.  Draft phase is
            O(K) per iteration but uses the smaller model.
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")

        self._total_drafted = 0
        self._total_accepted = 0

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        if hasattr(self.target_model, "device"):
            input_ids = input_ids.to(self.target_model.device)

        generated_ids = input_ids.clone()
        tokens_generated = 0
        start_time = time.perf_counter()

        while tokens_generated < max_tokens:
            remaining = max_tokens - tokens_generated
            k = min(self.num_draft_tokens, remaining)

            draft = self._draft_tokens(generated_ids, k, temperature)
            accepted_ids = self._verify_tokens(
                generated_ids, draft, temperature
            )

            generated_ids = torch.cat(
                [generated_ids, accepted_ids.unsqueeze(0)], dim=-1
            )
            tokens_generated += accepted_ids.shape[0]

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        tokens_per_sec = (
            (tokens_generated / elapsed_ms * 1000.0) if elapsed_ms > 0 else 0.0
        )
        acceptance_rate = (
            self._total_accepted / self._total_drafted
            if self._total_drafted > 0
            else 0.0
        )

        output_ids = generated_ids[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        return DecodingResult(
            text=text,
            tokens_generated=tokens_generated,
            latency_ms=round(elapsed_ms, 2),
            tokens_per_second=round(tokens_per_sec, 2),
            acceptance_rate=round(acceptance_rate, 4),
        )

    def _draft_tokens(
        self,
        context_ids: torch.Tensor,
        k: int,
        temperature: float,
    ) -> _DraftProposal:
        """Propose K candidate tokens using the draft model autoregressively.

        Args:
            context_ids: Current token sequence, shape (1, seq_len).
            k: Number of tokens to draft.
            temperature: Sampling temperature.

        Returns:
            _DraftProposal containing token IDs and their log-probabilities.

        Complexity:
            O(K) — K sequential forward passes through the draft model.
            Each pass is cheap because the draft model is small.
        """
        draft_ids: list[int] = []
        draft_log_probs: list[torch.Tensor] = []
        current_ids = context_ids.clone()

        for _ in range(k):
            with torch.no_grad():
                outputs = self.draft_model(input_ids=current_ids)
                logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            probs = _apply_temperature(logits, temperature)
            log_probs = torch.log(probs + 1e-10)

            token_id = torch.multinomial(probs, num_samples=1)  # (1, 1)
            token_log_prob = log_probs[0, token_id[0, 0]]

            draft_ids.append(token_id[0, 0].item())
            draft_log_probs.append(token_log_prob)

            current_ids = torch.cat([current_ids, token_id], dim=-1)

        self._total_drafted += k

        return _DraftProposal(
            token_ids=torch.tensor(draft_ids, device=context_ids.device),
            log_probs=torch.stack(draft_log_probs),
        )

    def _verify_tokens(
        self,
        context_ids: torch.Tensor,
        draft: _DraftProposal,
        temperature: float,
    ) -> torch.Tensor:
        """Verify draft tokens against the target model in a single forward pass.

        Uses rejection sampling: for each position i, accept the draft token
        with probability min(1, p_target(x_i) / p_draft(x_i)).  On rejection,
        resample from a corrected distribution.

        Args:
            context_ids: Original context before drafting, shape (1, seq_len).
            draft: The draft proposal containing token IDs and log-probs.
            temperature: Sampling temperature.

        Returns:
            Tensor of accepted token IDs, shape (num_accepted,).

        Complexity:
            O(1) target model forward passes — all K draft tokens are scored
            in a single batched call.  Post-processing is O(K * V) where
            V is the vocabulary size (for the rejection sampling correction).
        """
        candidate_ids = torch.cat(
            [context_ids, draft.token_ids.unsqueeze(0)], dim=-1
        )

        with torch.no_grad():
            outputs = self.target_model(input_ids=candidate_ids)
            # logits shape: (1, seq_len + K, vocab_size)
            all_logits = outputs.logits

        seq_len = context_ids.shape[1]
        k = draft.token_ids.shape[0]

        accepted: list[int] = []

        for i in range(k):
            target_logits = all_logits[:, seq_len + i - 1, :]  # position before draft token i
            target_probs = _apply_temperature(target_logits, temperature)

            draft_token = draft.token_ids[i]
            p_target = target_probs[0, draft_token]
            p_draft = torch.exp(draft.log_probs[i])

            acceptance_prob = torch.clamp(p_target / (p_draft + 1e-10), max=1.0)
            r = torch.rand(1, device=context_ids.device)

            if r < acceptance_prob:
                accepted.append(draft_token.item())
                self._total_accepted += 1
            else:
                # Rejection: resample from corrected distribution
                corrected = torch.clamp(
                    target_probs[0] - torch.exp(draft.log_probs[i]) * (target_probs[0] / (p_draft + 1e-10)),
                    min=0.0,
                )
                corrected_sum = corrected.sum()
                if corrected_sum > 0:
                    corrected = corrected / corrected_sum
                else:
                    corrected = target_probs[0]

                resampled = torch.multinomial(corrected.unsqueeze(0), num_samples=1)
                accepted.append(resampled[0, 0].item())
                self._total_accepted += 1
                break  # Stop verifying after first rejection

        # If all K tokens accepted, sample one bonus token from target
        if len(accepted) == k:
            bonus_logits = all_logits[:, seq_len + k - 1, :]
            bonus_probs = _apply_temperature(bonus_logits, temperature)
            bonus_token = torch.multinomial(bonus_probs, num_samples=1)
            accepted.append(bonus_token[0, 0].item())

        return torch.tensor(accepted, device=context_ids.device)


def _apply_temperature(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Apply temperature scaling and convert logits to probabilities.

    Args:
        logits: Raw logits from a model, shape (batch, vocab_size).
        temperature: Scaling factor. 0 = greedy (argmax).

    Returns:
        Probability distribution, shape (batch, vocab_size).

    Complexity:
        O(V) where V is the vocabulary size — single softmax pass.
    """
    if temperature <= 1e-8:
        # Greedy: one-hot on argmax
        indices = logits.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(logits).scatter_(-1, indices, 1.0)
    return F.softmax(logits / temperature, dim=-1)
