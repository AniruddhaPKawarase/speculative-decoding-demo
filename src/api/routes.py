"""FastAPI route definitions for the speculative decoding API.

Endpoints:
    POST /generate  — Generate text using speculative or standard decoding.
    GET  /health    — Server health and model status.
    GET  /benchmark — Run a live comparison benchmark.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Query

from src.models import (
    BenchmarkResult,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
)

if TYPE_CHECKING:
    from src.decoding.speculative import SpeculativeDecoder
    from src.decoding.standard import StandardDecoder

logger = logging.getLogger(__name__)

router = APIRouter()

# Module-level state set by main.py during startup
_speculative_decoder: SpeculativeDecoder | None = None
_standard_decoder: StandardDecoder | None = None
_config_model_name: str = ""
_config_draft_model: str = ""
_config_device: str = ""


def configure_decoders(
    speculative_decoder: SpeculativeDecoder,
    standard_decoder: StandardDecoder,
    model_name: str,
    draft_model: str,
    device: str,
) -> None:
    """Inject decoder instances into the route module.

    Called once during application startup to wire up the decoders
    without requiring global mutable state beyond this module.

    Args:
        speculative_decoder: Initialized speculative decoder instance.
        standard_decoder: Initialized standard decoder instance.
        model_name: Target model identifier for health reporting.
        draft_model: Draft model identifier for health reporting.
        device: Compute device string for health reporting.

    Complexity:
        O(1) — assigns references.
    """
    global _speculative_decoder, _standard_decoder
    global _config_model_name, _config_draft_model, _config_device

    _speculative_decoder = speculative_decoder
    _standard_decoder = standard_decoder
    _config_model_name = model_name
    _config_draft_model = draft_model
    _config_device = device


def _get_speculative_decoder() -> SpeculativeDecoder:
    """Retrieve the speculative decoder, raising if not initialized.

    Returns:
        The configured SpeculativeDecoder instance.

    Raises:
        HTTPException: 503 if decoders are not yet loaded.

    Complexity:
        O(1) — null check and return.
    """
    if _speculative_decoder is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")
    return _speculative_decoder


def _get_standard_decoder() -> StandardDecoder:
    """Retrieve the standard decoder, raising if not initialized.

    Returns:
        The configured StandardDecoder instance.

    Raises:
        HTTPException: 503 if decoders are not yet loaded.

    Complexity:
        O(1) — null check and return.
    """
    if _standard_decoder is None:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")
    return _standard_decoder


@router.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest) -> GenerateResponse:
    """Generate text using speculative or standard decoding.

    Args:
        request: Validated generation request with prompt and parameters.

    Returns:
        GenerateResponse with generated text, latency, and throughput.

    Raises:
        HTTPException: 500 on generation failure, 503 if models not loaded.

    Complexity:
        O(T/K) target forward passes for speculative decoding,
        O(T) for standard decoding, where T = max_tokens.
    """
    try:
        if request.use_speculative:
            decoder = _get_speculative_decoder()
            result = decoder.generate(
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            method = "speculative"
        else:
            decoder = _get_standard_decoder()
            result = decoder.generate(
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            method = "standard"

        return GenerateResponse(
            text=result.text,
            tokens_generated=result.tokens_generated,
            latency_ms=result.latency_ms,
            tokens_per_second=result.tokens_per_second,
            method=method,
            acceptance_rate=result.acceptance_rate if method == "speculative" else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=f"Generation error: {exc}") from exc


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return server health status and loaded model information.

    Returns:
        HealthResponse with status, model names, and device.

    Complexity:
        O(1) — returns cached configuration values.
    """
    status = "healthy" if _speculative_decoder is not None else "loading"
    return HealthResponse(
        status=status,
        target_model=_config_model_name,
        draft_model=_config_draft_model,
        device=_config_device,
    )


@router.get("/benchmark", response_model=BenchmarkResult)
async def benchmark(
    num_runs: int = Query(default=3, ge=1, le=20, description="Number of runs."),
    max_tokens: int = Query(default=100, ge=10, le=1024, description="Tokens per run."),
) -> BenchmarkResult:
    """Run a live benchmark comparing speculative vs standard decoding.

    Executes both decoding methods `num_runs` times and averages the results.

    Args:
        num_runs: Number of benchmark iterations to average.
        max_tokens: Token count per generation.

    Returns:
        BenchmarkResult with throughput, latency, speedup, and acceptance rate.

    Raises:
        HTTPException: 503 if models not loaded, 500 on benchmark failure.

    Complexity:
        O(num_runs * max_tokens) — linear in runs and tokens.
    """
    spec_decoder = _get_speculative_decoder()
    std_decoder = _get_standard_decoder()

    prompt = "Explain the theory of relativity in simple terms."
    std_latencies: list[float] = []
    std_tps: list[float] = []
    spec_latencies: list[float] = []
    spec_tps: list[float] = []
    acceptance_rates: list[float] = []

    try:
        for _ in range(num_runs):
            std_result = std_decoder.generate(prompt=prompt, max_tokens=max_tokens)
            std_latencies.append(std_result.latency_ms)
            std_tps.append(std_result.tokens_per_second)

            spec_result = spec_decoder.generate(prompt=prompt, max_tokens=max_tokens)
            spec_latencies.append(spec_result.latency_ms)
            spec_tps.append(spec_result.tokens_per_second)
            acceptance_rates.append(spec_result.acceptance_rate)

        avg_std_tps = sum(std_tps) / len(std_tps)
        avg_spec_tps = sum(spec_tps) / len(spec_tps)
        avg_std_lat = sum(std_latencies) / len(std_latencies)
        avg_spec_lat = sum(spec_latencies) / len(spec_latencies)
        avg_accept = sum(acceptance_rates) / len(acceptance_rates)
        speedup = avg_spec_tps / avg_std_tps if avg_std_tps > 0 else 0.0

        return BenchmarkResult(
            prompt=prompt,
            standard_tokens_per_sec=round(avg_std_tps, 2),
            speculative_tokens_per_sec=round(avg_spec_tps, 2),
            standard_latency_ms=round(avg_std_lat, 2),
            speculative_latency_ms=round(avg_spec_lat, 2),
            speedup=round(speedup, 2),
            acceptance_rate=round(avg_accept, 4),
            num_runs=num_runs,
        )
    except Exception as exc:
        logger.exception("Benchmark failed")
        raise HTTPException(status_code=500, detail=f"Benchmark error: {exc}") from exc
