"""Tests for mychatbot.session (UI-independent chat logic). No network calls."""

import os
from unittest.mock import MagicMock, patch

import pytest

from mychatbot import session
from mychatbot.chain import RateLimitError
from mychatbot.config import DEFAULT_MODEL, RETIRED_MODELS


class TestAvailableModels:
    def test_configured_model_first(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert session.available_models("my/model") == ["my/model"]

    def test_defaults_to_default_model(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert session.available_models() == [DEFAULT_MODEL]

    def test_env_list_deduplicated(self) -> None:
        with patch.dict(os.environ, {"mychatbot_MODELS": "a, b ,a,,c"}, clear=True):
            assert session.available_models("b") == ["b", "a", "c"]

    def test_no_retired_ids_offered(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert not set(session.available_models()) & RETIRED_MODELS


class TestState:
    def test_init_state_keeps_existing(self) -> None:
        state = {"messages": [{"role": "user", "content": "x"}]}
        session.init_state(state)
        assert state["messages"] == [{"role": "user", "content": "x"}]
        assert state["chain"] is None

    def test_get_or_create_chain_builds_once(self) -> None:
        state: dict = {}
        session.init_state(state)
        factory = MagicMock(return_value="chain-fn")
        assert session.get_or_create_chain(state, "m", "p", factory=factory) == "chain-fn"
        assert session.get_or_create_chain(state, "m", "p", factory=factory) == "chain-fn"
        factory.assert_called_once_with(model_name="m", system_prompt="p")

    def test_get_or_create_chain_propagates_value_error(self) -> None:
        state: dict = {"chain": None}
        factory = MagicMock(side_effect=ValueError("GROQ_API_KEY missing"))
        with pytest.raises(ValueError):
            session.get_or_create_chain(state, "m", "p", factory=factory)
        assert state["chain"] is None

    def test_default_factory_is_make_chain(self) -> None:
        state: dict = {"chain": None}
        with patch("mychatbot.chain._get_api_key", return_value="k"), patch(
            "mychatbot.chain.ChatGroq"
        ) as mock_groq:
            chain = session.get_or_create_chain(state, "some/model", "Be brief.")
        assert callable(chain)
        assert mock_groq.call_args.kwargs["model"] == "some/model"


class TestConversation:
    def test_add_and_reply(self) -> None:
        state: dict = {}
        session.init_state(state)
        session.add_user_message(state, "hi")
        chain = MagicMock(return_value="hello")
        assert session.get_reply(state, chain) == "hello"
        assert state["messages"] == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        chain.assert_called_once()

    def test_reply_error_leaves_history(self) -> None:
        state: dict = {}
        session.init_state(state)
        session.add_user_message(state, "hi")
        chain = MagicMock(side_effect=RateLimitError("429"))
        with pytest.raises(RateLimitError):
            session.get_reply(state, chain)
        assert state["messages"] == [{"role": "user", "content": "hi"}]

    def test_clear(self) -> None:
        state = {"messages": [{"role": "user", "content": "x"}], "chain": "c"}
        session.clear(state)
        assert state == {"messages": [], "chain": None}
