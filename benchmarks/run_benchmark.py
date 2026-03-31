"""Benchmark runner: compare speculative vs standard decoding.

Runs both decoding strategies across multiple prompts and token counts,
then outputs results as structured JSON.

Usage:
    python -m benchmarks.run_benchmark [--num-runs 5] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import get_settings
from src.decoding.speculative import SpeculativeDecoder
from src.decoding.standard import StandardDecoder

logger = logging.getLogger(__name__)

BENCHMARK_PROMPTS: list[str] = [
    "Explain the theory of relativity in simple terms.",
    "Write a Python function to sort a list using merge sort.",
    "What are the key differences between TCP and UDP?",
    "Describe the architecture of a modern web application.",
]

TOKEN_COUNTS: list[int] = [50, 100, 200]


@dataclass(frozen=True)
class BenchmarkEntry:
    """Immutable result for a single benchmark configuration.

    Attributes:
        prompt: The prompt used.
        max_tokens: Token generation limit.
        standard_latency_ms: Mean latency for standard decoding.
        standard_tokens_per_sec: Mean throughput for standard decoding.
        speculative_latency_ms: Mean latency for speculative decoding.
        speculative_tokens_per_sec: Mean throughput for speculative decoding.
        speedup: Speculative / standard throughput ratio.
        acceptance_rate: Mean draft token acceptance rate.
        num_runs: Number of averaged runs.

    Complexity:
        O(1) — all fields are scalar.
    """

    prompt: str
    max_tokens: int
    standard_latency_ms: float
    standard_tokens_per_sec: float
    speculative_latency_ms: float
    speculative_tokens_per_sec: float
    speedup: float
    acceptance_rate: float
    num_runs: int


@dataclass(frozen=True)
class BenchmarkSuite:
    """Immutable collection of benchmark results with metadata.

    Attributes:
        timestamp: ISO-format timestamp of the benchmark run.
        target_model: Name of the target model.
        draft_model: Name of the draft model.
        device: Compute device used.
        entries: List of individual benchmark entries.

    Complexity:
        O(E) where E = number of entries — for serialization.
    """

    timestamp: str
    target_model: str
    draft_model: str
    device: str
    entries: list[BenchmarkEntry] = field(default_factory=list)


def run_single_benchmark(
    speculative_decoder: SpeculativeDecoder,
    standard_decoder: StandardDecoder,
    prompt: str,
    max_tokens: int,
    num_runs: int,
) -> BenchmarkEntry:
    """Run a benchmark for a single prompt/token-count configuration.

    Args:
        speculative_decoder: The speculative decoder instance.
        standard_decoder: The standard decoder instance.
        prompt: Input prompt.
        max_tokens: Tokens to generate per run.
        num_runs: Number of runs to average.

    Returns:
        BenchmarkEntry with averaged metrics.

    Complexity:
        O(num_runs * max_tokens) — linear in runs and token count.
    """
    std_latencies: list[float] = []
    std_tps: list[float] = []
    spec_latencies: list[float] = []
    spec_tps: list[float] = []
    acceptance_rates: list[float] = []

    for run_idx in range(num_runs):
        logger.info(
            "Run %d/%d | prompt='%.40s...' | max_tokens=%d",
            run_idx + 1,
            num_runs,
            prompt,
            max_tokens,
        )

        std_result = standard_decoder.generate(prompt=prompt, max_tokens=max_tokens)
        std_latencies.append(std_result.latency_ms)
        std_tps.append(std_result.tokens_per_second)

        spec_result = speculative_decoder.generate(prompt=prompt, max_tokens=max_tokens)
        spec_latencies.append(spec_result.latency_ms)
        spec_tps.append(spec_result.tokens_per_second)
        acceptance_rates.append(spec_result.acceptance_rate)

    avg_std_tps = sum(std_tps) / len(std_tps)
    avg_spec_tps = sum(spec_tps) / len(spec_tps)
    speedup = avg_spec_tps / avg_std_tps if avg_std_tps > 0 else 0.0

    return BenchmarkEntry(
        prompt=prompt,
        max_tokens=max_tokens,
        standard_latency_ms=round(sum(std_latencies) / len(std_latencies), 2),
        standard_tokens_per_sec=round(avg_std_tps, 2),
        speculative_latency_ms=round(sum(spec_latencies) / len(spec_latencies), 2),
        speculative_tokens_per_sec=round(avg_spec_tps, 2),
        speedup=round(speedup, 2),
        acceptance_rate=round(sum(acceptance_rates) / len(acceptance_rates), 4),
        num_runs=num_runs,
    )


def run_full_benchmark(
    speculative_decoder: SpeculativeDecoder,
    standard_decoder: StandardDecoder,
    num_runs: int,
    target_model: str,
    draft_model: str,
    device: str,
) -> BenchmarkSuite:
    """Run the full benchmark suite across all prompts and token counts.

    Args:
        speculative_decoder: The speculative decoder instance.
        standard_decoder: The standard decoder instance.
        num_runs: Runs per configuration.
        target_model: Name of the target model (for metadata).
        draft_model: Name of the draft model (for metadata).
        device: Device string (for metadata).

    Returns:
        BenchmarkSuite with all entries and metadata.

    Complexity:
        O(P * T * num_runs * max_tokens) where P = prompts, T = token counts.
    """
    timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entries: list[BenchmarkEntry] = []

    total = len(BENCHMARK_PROMPTS) * len(TOKEN_COUNTS)
    idx = 0

    for prompt in BENCHMARK_PROMPTS:
        for max_tokens in TOKEN_COUNTS:
            idx += 1
            logger.info("Benchmark %d/%d", idx, total)
            entry = run_single_benchmark(
                speculative_decoder=speculative_decoder,
                standard_decoder=standard_decoder,
                prompt=prompt,
                max_tokens=max_tokens,
                num_runs=num_runs,
            )
            entries.append(entry)

    return BenchmarkSuite(
        timestamp=timestamp,
        target_model=target_model,
        draft_model=draft_model,
        device=device,
        entries=entries,
    )


def _serialize_suite(suite: BenchmarkSuite) -> dict:
    """Serialize a BenchmarkSuite to a JSON-compatible dict.

    Args:
        suite: The benchmark suite to serialize.

    Returns:
        Dictionary suitable for json.dumps().

    Complexity:
        O(E) where E = number of entries.
    """
    return {
        "timestamp": suite.timestamp,
        "target_model": suite.target_model,
        "draft_model": suite.draft_model,
        "device": suite.device,
        "entries": [asdict(e) for e in suite.entries],
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv).

    Returns:
        Parsed namespace with num_runs and output path.

    Complexity:
        O(N) where N = number of arguments.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark speculative vs standard decoding."
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=3,
        help="Number of runs per configuration (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmarks/results.json",
        help="Output JSON file path (default: benchmarks/results.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point: load models, run benchmarks, write results.

    Args:
        argv: Optional CLI arguments for testing.

    Complexity:
        Dominated by model loading O(M) + benchmark execution
        O(P * T * R * max_tokens).
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    settings = get_settings()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    logger.info("Loading target model: %s", settings.MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(settings.MODEL_NAME)
    target_model = AutoModelForCausalLM.from_pretrained(
        settings.MODEL_NAME,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        target_model = target_model.to(device)
    target_model.eval()

    logger.info("Loading draft model: %s", settings.DRAFT_MODEL)
    draft_model = AutoModelForCausalLM.from_pretrained(
        settings.DRAFT_MODEL,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        draft_model = draft_model.to(device)
    draft_model.eval()

    speculative_decoder = SpeculativeDecoder(
        target_model=target_model,
        draft_model=draft_model,
        tokenizer=tokenizer,
        num_draft_tokens=settings.NUM_DRAFT_TOKENS,
    )
    standard_decoder = StandardDecoder(model=target_model, tokenizer=tokenizer)

    logger.info("Starting benchmark suite (%d runs per config)...", args.num_runs)
    suite = run_full_benchmark(
        speculative_decoder=speculative_decoder,
        standard_decoder=standard_decoder,
        num_runs=args.num_runs,
        target_model=settings.MODEL_NAME,
        draft_model=settings.DRAFT_MODEL,
        device=str(device),
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(_serialize_suite(suite), indent=2))
    logger.info("Results written to %s", output_path)


if __name__ == "__main__":
    main()
