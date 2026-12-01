"""Configuration loading for mychatbot."""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# Fallback Groq model id when mychatbot_MODEL is not set. Hosted ids are retired
# from time to time: check https://console.groq.com/docs/models and set
# mychatbot_MODEL (environment or .env) rather than editing this line.
# Checked 2026-11-30: openai/gpt-oss-20b is a production model on
# https://console.groq.com/docs/models. RETIRED_MODELS lists chat ids that
# https://console.groq.com/docs/deprecations gives a past shutdown date.
DEFAULT_MODEL = "openai/gpt-oss-20b"
RETIRED_MODELS = frozenset(
    {
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "llama-3.1-70b-versatile",
        "mixtral-8x7b-32768",
        "qwen/qwen3-32b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "moonshotai/kimi-k2-instruct-0905",
        "moonshotai/kimi-k2-instruct",
        "gemma2-9b-it",
        "deepseek-r1-distill-llama-70b",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "qwen/qwen3.6-27b",
        "groq/compound",
        "groq/compound-mini",
    }
)
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


@dataclass
class Config:
    """Application configuration loaded from environment variables."""

    model_name: str = field(
        default_factory=lambda: os.getenv("mychatbot_MODEL") or DEFAULT_MODEL
    )
    system_prompt: str = field(
        default_factory=lambda: (
            os.getenv("mychatbot_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT
        )
    )

    def __post_init__(self) -> None:
        """Load .env file after initialization."""
        load_dotenv()
        if not os.getenv("mychatbot_MODEL"):
            object.__setattr__(
                self, "model_name", os.getenv("mychatbot_MODEL") or DEFAULT_MODEL
            )
        if not os.getenv("mychatbot_SYSTEM_PROMPT"):
            object.__setattr__(
                self,
                "system_prompt",
                os.getenv("mychatbot_SYSTEM_PROMPT") or DEFAULT_SYSTEM_PROMPT,
            )


def get_config() -> Config:
    """Get application configuration.

    Returns:
        Config instance with model and system prompt from env vars.
    """
    return Config()
