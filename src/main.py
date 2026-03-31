"""FastAPI application entry point for the Speculative Decoding Demo.

Initializes models on startup and exposes the generation API.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
from fastapi import FastAPI
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.api.routes import configure_decoders, router
from src.config import get_settings
from src.decoding.speculative import SpeculativeDecoder
from src.decoding.standard import StandardDecoder

logger = logging.getLogger(__name__)


def _resolve_device(device_setting: str) -> torch.device:
    """Resolve the compute device from a configuration string.

    Args:
        device_setting: Device string — "auto", "cuda", "cpu", or a specific
            CUDA device like "cuda:0".

    Returns:
        Resolved torch.device instance.

    Complexity:
        O(1) — simple conditional check.
    """
    if device_setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_setting)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler: load models on startup, clean up on shutdown.

    Loads the target and draft models from HuggingFace, initializes both
    decoders, and injects them into the route module.

    Args:
        app: The FastAPI application instance.

    Yields:
        None — control passes to the running application.

    Complexity:
        O(M) where M is the combined model parameter count — dominated
        by model loading from disk/network.
    """
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL))

    device = _resolve_device(settings.DEVICE)
    logger.info("Using device: %s", device)

    logger.info("Loading target model: %s", settings.MODEL_NAME)
    target_tokenizer = AutoTokenizer.from_pretrained(settings.MODEL_NAME)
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
        tokenizer=target_tokenizer,
        num_draft_tokens=settings.NUM_DRAFT_TOKENS,
    )
    standard_decoder = StandardDecoder(
        model=target_model,
        tokenizer=target_tokenizer,
    )

    configure_decoders(
        speculative_decoder=speculative_decoder,
        standard_decoder=standard_decoder,
        model_name=settings.MODEL_NAME,
        draft_model=settings.DRAFT_MODEL,
        device=str(device),
    )

    logger.info("Models loaded. Server ready.")
    yield
    logger.info("Shutting down. Releasing model memory.")


app = FastAPI(
    title="Speculative Decoding Demo",
    description="Fast LLM inference via draft-then-verify speculative decoding.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "src.main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level=settings.LOG_LEVEL.lower(),
    )
