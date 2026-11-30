"""Shared pieces for the CrewAI example scripts: the local LLM and a web search tool.

The LLM settings come from environment variables, so no key or address is typed into a script:

- LLM_BASE_URL (default http://localhost:1234/v1): an OpenAI-compatible server, LM Studio by default
- LLM_API_KEY (default "lm-studio"): LM Studio accepts any value
- LLM_MODEL (default "qwen/qwen3-1.7b"): a model id loaded in the server

CrewAI 1.x talks to OpenAI-compatible servers natively; the "openai/" prefix selects that provider.
"""
import os

from crewai import LLM
from crewai.tools import tool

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


def make_llm(temperature=0.0):
    """Build the CrewAI LLM for the local OpenAI-compatible server."""
    base_url, api_key, model = llm_settings()
    return LLM(model=f"openai/{model}", base_url=base_url, api_key=api_key, temperature=temperature)


@tool("Web search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo and return the top results as title, link and snippet lines."""
    from ddgs import DDGS  # imported here so the scripts load without network access

    try:
        results = DDGS().text(query, max_results=5)
    except Exception as exc:  # search is best effort; the agent can carry on without it
        return f"Search failed: {exc}"
    return "\n".join(f"- {r.get('title')} ({r.get('href')}): {r.get('body')}" for r in results) or "No results."
