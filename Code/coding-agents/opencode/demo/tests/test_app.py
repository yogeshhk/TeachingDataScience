"""Tests for mychatbot.app module."""

from unittest.mock import MagicMock, Mock, patch

import pytest

from mychatbot import app as mychatbot_app
from mychatbot.chain import ChatChainError


class TestStreamlitApp:
    """Tests for Streamlit app functions."""

    def test_init_session_state(self) -> None:
        """Test that init_session_state initializes messages and chain."""
        mock_st = MagicMock()
        mock_st.session_state = {}

        with patch("mychatbot.app.st", mock_st):
            mychatbot_app.init_session_state()

        assert "messages" in mock_st.session_state
        assert "chain" in mock_st.session_state

    def test_handle_user_input_shows_reply(self) -> None:
        """The page records both messages and draws the reply."""
        mock_st = MagicMock()
        mock_st.session_state = {"messages": [], "chain": None}
        chain = Mock(return_value="hi there")

        with patch("mychatbot.app.st", mock_st):
            mychatbot_app.handle_user_input("hello", chain)

        assert [m["role"] for m in mock_st.session_state["messages"]] == ["user", "assistant"]
        mock_st.markdown.assert_any_call("hi there")

    def test_handle_user_input_shows_error(self) -> None:
        """A chain error is shown with its user message."""
        mock_st = MagicMock()
        mock_st.session_state = {"messages": [], "chain": None}
        chain = Mock(side_effect=ChatChainError("boom"))

        with patch("mychatbot.app.st", mock_st):
            mychatbot_app.handle_user_input("hello", chain)

        mock_st.error.assert_called_once_with(ChatChainError.user_message)

    def test_get_chain_stops_on_missing_key(self) -> None:
        """A ValueError from building the chain is shown and the run stops."""
        mock_st = MagicMock()
        mock_st.session_state = {"messages": [], "chain": None}
        mock_st.stop.side_effect = RuntimeError("stopped")

        with (
            patch("mychatbot.app.st", mock_st),
            patch("mychatbot.session.make_chain", side_effect=ValueError("no key")),
        ):
            with pytest.raises(RuntimeError, match="stopped"):
                mychatbot_app.get_chain("m", "p")

        mock_st.error.assert_called_once_with("no key")

    def test_page_renders_headless(self) -> None:
        """Render the page with Streamlit's test runner; no chat input, so no LLM call."""
        import os

        app_test = pytest.importorskip("streamlit.testing.v1").AppTest
        path = os.path.join(os.path.dirname(mychatbot_app.__file__), "app.py")
        with patch.dict(os.environ, {"mychatbot_MODEL": "my/model"}):
            at = app_test.from_file(path, default_timeout=60).run()
        assert not at.exception
        assert at.sidebar.selectbox[0].value == "my/model"

    def test_clear_conversation(self) -> None:
        mock_st = MagicMock()
        mock_st.session_state = {"messages": [{"role": "user", "content": "x"}], "chain": "c"}

        with patch("mychatbot.app.st", mock_st):
            mychatbot_app.clear_conversation()

        assert mock_st.session_state == {"messages": [], "chain": None}
