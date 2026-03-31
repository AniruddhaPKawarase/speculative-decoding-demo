"""Application configuration via Pydantic Settings.

Loads configuration from environment variables and .env files.
All settings are immutable after initialization.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables.

    Attributes:
        MODEL_NAME: HuggingFace model ID for the target (verifier) model.
        DRAFT_MODEL: HuggingFace model ID for the draft (proposer) model.
        MAX_TOKENS: Default maximum tokens to generate per request.
        NUM_DRAFT_TOKENS: Number of tokens the draft model proposes per iteration.
        TEMPERATURE: Default sampling temperature.
        HOST: Server bind address.
        PORT: Server bind port.
        DEVICE: Torch device string (e.g. "cuda", "cpu", "auto").
        LOG_LEVEL: Logging level.

    Complexity:
        O(1) — all attribute access is constant-time.
    """

    MODEL_NAME: str = "meta-llama/Llama-2-7b-hf"
    DRAFT_MODEL: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    MAX_TOKENS: int = 128
    NUM_DRAFT_TOKENS: int = 5
    TEMPERATURE: float = 1.0
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEVICE: str = "auto"
    LOG_LEVEL: str = "INFO"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "frozen": True,
    }


def get_settings() -> Settings:
    """Create and return an immutable Settings instance.

    Returns:
        Settings: Frozen application configuration.

    Complexity:
        O(1) — reads cached environment variables.
    """
    return Settings()
