"""
Tests for the Google ADK examples.
Offline: yfinance is mocked and the agents run on a fake model, so no Google API key or network is needed.
Tool helper functions (get_stock_price, web_search, etc.) are tested in isolation.
"""
import asyncio
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from google.adk.agents import Agent  # noqa: E402
from google.adk.models import BaseLlm, LlmResponse  # noqa: E402
from google.genai import types  # noqa: E402


class FakeLlm(BaseLlm):
    """A model that answers every request with fixed text and records what it was sent."""

    reply: str = "fake reply"
    seen: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.append(llm_request)
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.reply)]))


class TestWebSearch:
    def test_returns_string(self):
        from multi_agent import web_search
        result = web_search("NVIDIA AI chips")
        assert isinstance(result, str)

    def test_result_contains_query(self):
        from multi_agent import web_search
        result = web_search("market trends 2025")
        assert "market trends 2025" in result

    def test_non_empty_result(self):
        from multi_agent import web_search
        result = web_search("anything")
        assert len(result) > 0


class TestGetStockData:
    def test_returns_dict(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"currentPrice": 875.50}
        mock_ticker.recommendations.tail.return_value.to_dict.return_value = {}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from multi_agent import get_stock_data
            result = get_stock_data("NVDA")
            assert isinstance(result, dict)
            assert "price" in result

    def test_price_value(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"currentPrice": 123.45}
        mock_ticker.recommendations.tail.return_value.to_dict.return_value = {}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from multi_agent import get_stock_data
            result = get_stock_data("AAPL")
            assert result["price"] == 123.45


class TestSingleAgentTools:
    def test_get_stock_price_returns_dict(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"currentPrice": 500.0}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from single_agent import get_stock_price
            result = get_stock_price("MSFT")
            assert isinstance(result, dict)
            assert "symbol" in result
            assert result["symbol"] == "MSFT"

    def test_get_stock_price_missing_price(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {}  # no currentPrice key
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from single_agent import get_stock_price
            result = get_stock_price("UNKNOWN")
            assert result["price"] is None


class TestMultipleToolsAgent:
    def test_get_stock_price_returns_float(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"currentPrice": 800.0}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from agent_with_multipletools import get_stock_price
            result = get_stock_price("NVDA")
            assert isinstance(result, float)

    def test_get_company_info_returns_dict(self):
        mock_ticker = MagicMock()
        mock_ticker.info = {"longName": "NVIDIA Corp", "sector": "Technology",
                            "longBusinessSummary": "Makes GPUs"}
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from agent_with_multipletools import get_company_info
            result = get_company_info("NVDA")
            assert isinstance(result, dict)
            assert "name" in result
            assert "sector" in result

    def test_get_analyst_recommendations_returns_string(self):
        mock_ticker = MagicMock()
        mock_ticker.recommendations.to_string.return_value = "Buy: 15, Hold: 5, Sell: 2"
        with patch("yfinance.Ticker", return_value=mock_ticker):
            from agent_with_multipletools import get_analyst_recommendations
            result = get_analyst_recommendations("NVDA")
            assert isinstance(result, str)


class TestAgentsBuild:
    """Every example module imports with the real google.adk and defines a valid agent."""

    @pytest.mark.parametrize("module, attr, tool_count", [
        ("simple_agent", "root_agent", 1),
        ("single_agent", "agent", 1),
        ("agent_with_multipletools", "agent", 3),
        ("agent_with_session_management", "agent", 2),
        ("agent_with_structured_output", "agent", 2),
        ("agent_with_google_search_grounding", "agent", 1),
    ])
    def test_agent_defined(self, module, attr, tool_count):
        mod = __import__(module)
        agent = getattr(mod, attr)
        assert isinstance(agent, Agent)
        assert len(agent.tools) == tool_count

    def test_default_model_and_override(self, monkeypatch):
        import adk_runner
        monkeypatch.delenv("GEMINI_MODEL", raising=False)
        assert adk_runner.gemini_model() == "gemini-3.5-flash-lite"
        monkeypatch.setenv("GEMINI_MODEL", "gemini-other")
        assert adk_runner.gemini_model() == "gemini-other"

    def test_multi_agent_team(self):
        import multi_agent
        names = [a.name for a in multi_agent.coordinator.sub_agents]
        assert names == ["web_agent", "finance_agent"]

    def test_structured_output_schema(self):
        import agent_with_structured_output as m
        assert m.agent.output_schema is m.StockAnalysis


class TestRunnerOffline:
    def test_ask_once_returns_final_text(self):
        import adk_runner
        agent = Agent(name="t", model=FakeLlm(model="fake", reply="hello there", seen=[]), instruction="be brief")
        assert adk_runner.ask_once(agent, "hi") == "hello there"

    def test_session_keeps_history(self):
        import adk_runner
        llm = FakeLlm(model="fake", reply="ok", seen=[])
        chat = adk_runner.AgentChat(Agent(name="t", model=llm, instruction="remember"))
        chat.ask("first question")
        first_session = chat.session_id
        chat.ask("second question")
        assert chat.session_id == first_session
        last_request_text = str(llm.seen[-1].contents)
        assert "first question" in last_request_text
        assert "second question" in last_request_text

    def test_ask_async(self):
        import adk_runner
        agent = Agent(name="t", model=FakeLlm(model="fake", reply="async ok", seen=[]))
        assert asyncio.run(adk_runner.AgentChat(agent).ask_async("hi")) == "async ok"
