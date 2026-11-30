"""
One place for the LLM settings of this folder. Default: LM Studio's OpenAI-compatible server on this machine.

    LLM_BASE_URL   default http://localhost:1234/v1
    LLM_API_KEY    default lm-studio
    LLM_MODEL      default qwen/qwen3-1.7b

For a cloud server (Groq, OpenAI, ...) set all three to that provider's endpoint, key and a current model id.
"""
import os
import re

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "qwen/qwen3-1.7b"


def llm_settings():
    """Return (base_url, api_key, model) from the environment, with LM Studio defaults."""
    return (
        os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        os.environ.get("LLM_API_KEY", DEFAULT_API_KEY),
        os.environ.get("LLM_MODEL", DEFAULT_MODEL),
    )


def make_chat_llm(model=None, temperature=0.3, max_tokens=1000):
    """LangChain chat model on the configured OpenAI-compatible server."""
    from langchain_openai import ChatOpenAI

    base_url, api_key, env_model = llm_settings()
    return ChatOpenAI(base_url=base_url, api_key=api_key, model=model or env_model,
                      temperature=temperature, max_tokens=max_tokens, max_retries=1)


def make_llamaindex_llm(model=None, temperature=0.3, max_tokens=1000):
    """LlamaIndex LLM on the configured OpenAI-compatible server."""
    from llama_index.llms.openai_like import OpenAILike

    base_url, api_key, env_model = llm_settings()
    return OpenAILike(model=model or env_model, api_base=base_url, api_key=api_key, is_chat_model=True,
                      temperature=temperature, max_tokens=max_tokens, context_window=8192, timeout=120)


def clean_reply(text):
    """Remove a <think>...</think> block and surrounding whitespace from a model reply."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
