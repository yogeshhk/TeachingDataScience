"""The local LM Studio model shared by the Agno examples.

Settings come from environment variables, so no key or address is typed into a script:

- LLM_BASE_URL (default http://localhost:1234/v1): the OpenAI-compatible server, LM Studio by default
- LLM_API_KEY (default "lm-studio"): LM Studio accepts any value
- LLM_MODEL (default "qwen/qwen3-1.7b"): a model id loaded in LM Studio
"""
import os

from agno.models.lmstudio import LMStudio

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "qwen/qwen3-1.7b"


def llm_settings():
    """Return (base_url, api_key, model) from the environment, with local defaults."""
    return (
        os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        os.environ.get("LLM_API_KEY", DEFAULT_API_KEY),
        os.environ.get("LLM_MODEL", DEFAULT_MODEL),
    )


def make_model():
    """Build the Agno LM Studio model from the environment settings."""
    base_url, api_key, model = llm_settings()
    return LMStudio(id=model, base_url=base_url, api_key=api_key)
