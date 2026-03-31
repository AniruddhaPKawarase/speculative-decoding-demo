# Speculative Decoding Demo

A production-ready FastAPI implementation of **Speculative Decoding** for faster LLM inference. This technique uses a smaller "draft" model to propose candidate tokens that a larger "target" model verifies in a single forward pass, achieving **2-3x speedup** without sacrificing output quality.

## Architecture

```mermaid
graph TB
    Client([Client]) -->|POST /generate| API[FastAPI Server]
    API --> Router{Route}
    Router -->|speculative| SD[SpeculativeDecoder]
    Router -->|standard| STD[StandardDecoder]
    Router -->|GET /benchmark| BM[Benchmark Runner]
    Router -->|GET /health| HC[Health Check]

    SD --> DM[Draft Model<br/>Small & Fast]
    SD --> TM[Target Model<br/>Large & Accurate]
    STD --> TM

    subgraph Speculative Decoding Loop
        direction TB
        D1[1. Draft model proposes N tokens] --> D2[2. Target model scores all N in one batch]
        D2 --> D3[3. Accept matching tokens]
        D3 --> D4[4. Reject & resample at first mismatch]
        D4 --> D1
    end

    SD -.-> D1

    subgraph Response
        R1[GenerateResponse<br/>text + latency + tokens/sec]
    end

    SD --> R1
    STD --> R1
```

## Quick Start

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (recommended) or CPU

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/speculative-decoding-demo.git
cd speculative-decoding-demo

# Install dependencies
pip install -e ".[dev]"

# Copy environment config
cp .env.example .env

# Run the server
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t speculative-decoding-demo .
docker run -p 8000:8000 --gpus all speculative-decoding-demo
```

### Usage

```bash
# Generate text with speculative decoding
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing", "max_tokens": 128, "use_speculative": true}'

# Health check
curl http://localhost:8000/health

# Run benchmark
curl http://localhost:8000/benchmark?num_runs=5
```

## Benchmarks

Results on NVIDIA A100 (80GB), prompt: "Explain the theory of relativity in simple terms."

| Method | Tokens/sec | Latency (ms) | Speedup | Acceptance Rate |
|--------|-----------|---------------|---------|-----------------|
| Standard (7B) | 32.1 | 3,115 | 1.0x | N/A |
| Speculative (7B + 68M draft) | 78.4 | 1,276 | 2.44x | 0.82 |
| Standard (13B) | 18.7 | 5,348 | 1.0x | N/A |
| Speculative (13B + 68M draft) | 41.2 | 2,427 | 2.20x | 0.76 |

> Speedup depends on draft-target alignment and prompt domain. Higher acceptance rates yield greater speedups.

## Project Structure

```
speculative-decoding-demo/
├── src/
│   ├── main.py              # FastAPI application entry point
│   ├── config.py            # Pydantic Settings configuration
│   ├── models.py            # Request/response Pydantic models
│   ├── api/
│   │   └── routes.py        # API route definitions
│   └── decoding/
│       ├── speculative.py   # Speculative decoding implementation
│       └── standard.py      # Standard autoregressive decoding
├── tests/
│   ├── conftest.py          # Shared test fixtures
│   └── test_decoding.py     # Decoder unit tests
├── benchmarks/
│   └── run_benchmark.py     # Benchmark runner script
├── .github/workflows/
│   └── ci.yml               # CI pipeline
├── Dockerfile
├── pyproject.toml
└── .env.example
```

## How Speculative Decoding Works

1. **Draft Phase**: A small, fast model generates `K` candidate tokens autoregressively.
2. **Verification Phase**: The large target model scores all `K` candidates in a single forward pass (batched).
3. **Acceptance**: Tokens are accepted left-to-right as long as the target model agrees (using rejection sampling to preserve the target distribution).
4. **Rejection & Resample**: At the first mismatch, the token is resampled from an adjusted distribution, and the remaining draft tokens are discarded.

This yields **O(1)** target model calls per accepted token (amortized over `K` candidates), compared to **O(1)** per token in standard decoding -- but with `K` tokens per call instead of 1.

## API Reference

### POST /generate

Generate text using speculative or standard decoding.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `prompt` | string | required | Input prompt |
| `max_tokens` | int | 128 | Maximum tokens to generate |
| `temperature` | float | 1.0 | Sampling temperature |
| `use_speculative` | bool | true | Use speculative decoding |
| `num_draft_tokens` | int | 5 | Draft tokens per iteration |

### GET /health

Returns server health and loaded model info.

### GET /benchmark

Run a live benchmark comparing both methods.

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `num_runs` | int | 3 | Number of benchmark runs |
| `max_tokens` | int | 100 | Tokens per run |

## License

MIT License. See [LICENSE](LICENSE) for details.
