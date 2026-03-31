"""Pydantic models for API request/response validation.

All models are frozen (immutable) to prevent accidental mutation.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request body for the /generate endpoint.

    Attributes:
        prompt: The input text to continue generating from.
        max_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (higher = more random).
        use_speculative: Whether to use speculative decoding.
        num_draft_tokens: Number of draft tokens proposed per speculative iteration.

    Complexity:
        O(1) — validation is constant-time for scalar fields.
    """

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=10_000,
        description="Input prompt text.",
    )
    max_tokens: int = Field(
        default=128,
        ge=1,
        le=4096,
        description="Maximum tokens to generate.",
    )
    temperature: float = Field(
        default=1.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature.",
    )
    use_speculative: bool = Field(
        default=True,
        description="Use speculative decoding instead of standard.",
    )
    num_draft_tokens: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Draft tokens per speculative iteration.",
    )

    model_config = {"frozen": True}


class GenerateResponse(BaseModel):
    """Response body from the /generate endpoint.

    Attributes:
        text: The generated text output.
        tokens_generated: Total number of tokens produced.
        latency_ms: End-to-end generation latency in milliseconds.
        tokens_per_second: Throughput in tokens per second.
        method: Decoding method used ("speculative" or "standard").
        acceptance_rate: Fraction of draft tokens accepted (speculative only).

    Complexity:
        O(1) — all fields are scalar.
    """

    text: str = Field(description="Generated text.")
    tokens_generated: int = Field(description="Number of tokens generated.")
    latency_ms: float = Field(description="Generation latency in milliseconds.")
    tokens_per_second: float = Field(description="Throughput (tokens/sec).")
    method: str = Field(description="Decoding method used.")
    acceptance_rate: float | None = Field(
        default=None,
        description="Draft token acceptance rate (speculative only).",
    )

    model_config = {"frozen": True}


class BenchmarkResult(BaseModel):
    """Result of a single benchmark comparison.

    Attributes:
        prompt: The prompt used for benchmarking.
        standard_tokens_per_sec: Standard decoding throughput.
        speculative_tokens_per_sec: Speculative decoding throughput.
        standard_latency_ms: Standard decoding latency.
        speculative_latency_ms: Speculative decoding latency.
        speedup: Ratio of speculative speed to standard speed.
        acceptance_rate: Average draft token acceptance rate.
        num_runs: Number of runs averaged over.

    Complexity:
        O(1) — all fields are scalar.
    """

    prompt: str = Field(description="Benchmark prompt.")
    standard_tokens_per_sec: float = Field(description="Standard throughput.")
    speculative_tokens_per_sec: float = Field(description="Speculative throughput.")
    standard_latency_ms: float = Field(description="Standard latency (ms).")
    speculative_latency_ms: float = Field(description="Speculative latency (ms).")
    speedup: float = Field(description="Speculative / standard speed ratio.")
    acceptance_rate: float = Field(description="Mean draft acceptance rate.")
    num_runs: int = Field(description="Number of benchmark runs.")

    model_config = {"frozen": True}


class HealthResponse(BaseModel):
    """Response body for the /health endpoint.

    Attributes:
        status: Server status string.
        target_model: Name of the loaded target model.
        draft_model: Name of the loaded draft model.
        device: Device models are running on.

    Complexity:
        O(1) — all fields are scalar.
    """

    status: str = Field(description="Server health status.")
    target_model: str = Field(description="Target model identifier.")
    draft_model: str = Field(description="Draft model identifier.")
    device: str = Field(description="Compute device.")

    model_config = {"frozen": True}
