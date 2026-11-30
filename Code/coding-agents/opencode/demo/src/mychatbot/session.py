"""Chat session logic shared by the user interfaces (no Streamlit import).

The Streamlit page (app.py) keeps its state in ``st.session_state``; these
functions work on any mutable mapping, so they are tested without Streamlit.
"""

import os
from typing import Callable, MutableMapping, Optional

from mychatbot.chain import make_chain
from mychatbot.config import DEFAULT_MODEL

ChainFn = Callable[[list[dict[str, str]]], str]

# Extra model ids offered in the picker, besides the configured one.
# Override with a comma-separated list in mychatbot_MODELS.
SUGGESTED_MODELS: list[str] = []


def available_models(current: Optional[str] = None) -> list[str]:
    """Model ids for the picker: the configured model first, no repeats.

    Args:
        current: The configured model (from Config); DEFAULT_MODEL if None.

    Returns:
        List of model ids.
    """
    extra = os.getenv("mychatbot_MODELS")
    suggestions = (
        [m.strip() for m in extra.split(",") if m.strip()] if extra else SUGGESTED_MODELS
    )
    models: list[str] = []
    for m in [current or DEFAULT_MODEL, *suggestions]:
        if m and m not in models:
            models.append(m)
    return models


def init_state(state: MutableMapping) -> None:
    """Add empty ``messages`` and ``chain`` entries if missing.

    Args:
        state: Session state mapping.
    """
    state.setdefault("messages", [])
    state.setdefault("chain", None)


def get_or_create_chain(
    state: MutableMapping,
    model_name: str,
    system_prompt: str,
    factory: Optional[Callable[..., ChainFn]] = None,
) -> ChainFn:
    """Return the cached chain, building it on first use.

    Args:
        state: Session state mapping.
        model_name: The model to use.
        system_prompt: The system prompt to use.
        factory: Chain builder (make_chain by default; replaced in tests).

    Returns:
        The chain callable.

    Raises:
        ValueError: If the chain cannot be built (for example, no API key).
    """
    if state.get("chain") is None:
        build = factory or make_chain
        state["chain"] = build(model_name=model_name, system_prompt=system_prompt)
    return state["chain"]


def add_user_message(state: MutableMapping, text: str) -> None:
    """Append a user message to the history."""
    state["messages"].append({"role": "user", "content": text})


def get_reply(state: MutableMapping, chain: ChainFn) -> str:
    """Send the history to the chain and append the assistant's reply.

    Args:
        state: Session state mapping holding ``messages``.
        chain: The chain callable.

    Returns:
        The assistant's response.

    Raises:
        ChatChainError: If the chain fails; the history is left unchanged.
    """
    response = chain(state["messages"])
    state["messages"].append({"role": "assistant", "content": response})
    return response


def clear(state: MutableMapping) -> None:
    """Drop the history and the cached chain (a new model or prompt takes effect)."""
    state["messages"] = []
    state["chain"] = None
