"""Standard autoregressive decoding for baseline comparison.

Generates tokens one at a time using the target model.  This serves as
the baseline against which speculative decoding is benchmarked.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.decoding.speculative import DecodingResult, ModelProtocol, TokenizerProtocol

logger = logging.getLogger(__name__)


@dataclass
class StandardDecoder:
    """Standard autoregressive token-by-token decoder.

    Generates each token by running the full target model, sampling from
    the output distribution, and appending to the sequence.

    Attributes:
        model: The target language model.
        tokenizer: Tokenizer compatible with the model.

    Complexity:
        - generate(): O(T) forward passes through the target model for
          T generated tokens.  Each pass processes the full sequence.
    """

    model: ModelProtocol
    tokenizer: TokenizerProtocol

    def generate(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 1.0,
    ) -> DecodingResult:
        """Generate text using standard autoregressive decoding.

        Args:
            prompt: Input text to continue from.
            max_tokens: Maximum number of new tokens to generate.
            temperature: Sampling temperature. Values > 1.0 increase randomness.

        Returns:
            DecodingResult with generated text and timing metrics.
            acceptance_rate is always 0.0 (not applicable for standard decoding).

        Raises:
            ValueError: If max_tokens < 1 or temperature < 0.

        Complexity:
            O(T) target model forward passes where T = max_tokens.
            Each forward pass is O(S^2) for transformer attention over
            sequence length S (model-internal complexity).
        """
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        if hasattr(self.model, "device"):
            input_ids = input_ids.to(self.model.device)

        generated_ids = input_ids.clone()
        tokens_generated = 0
        start_time = time.perf_counter()

        for _ in range(max_tokens):
            with torch.no_grad():
                outputs = self.model(input_ids=generated_ids)
                logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            probs = _apply_temperature_standard(logits, temperature)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)

            generated_ids = torch.cat([generated_ids, next_token], dim=-1)
            tokens_generated += 1

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        tokens_per_sec = (
            (tokens_generated / elapsed_ms * 1000.0) if elapsed_ms > 0 else 0.0
        )

        output_ids = generated_ids[0, input_ids.shape[1]:]
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)

        return DecodingResult(
            text=text,
            tokens_generated=tokens_generated,
            latency_ms=round(elapsed_ms, 2),
            tokens_per_second=round(tokens_per_sec, 2),
            acceptance_rate=0.0,
        )


def _apply_temperature_standard(
    logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Apply temperature scaling and convert logits to probabilities.

    Args:
        logits: Raw logits from the model, shape (batch, vocab_size).
        temperature: Scaling factor. 0 = greedy (argmax).

    Returns:
        Probability distribution, shape (batch, vocab_size).

    Complexity:
        O(V) where V is the vocabulary size — single softmax pass.
    """
    if temperature <= 1e-8:
        indices = logits.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(logits).scatter_(-1, indices, 1.0)
    return F.softmax(logits / temperature, dim=-1)
