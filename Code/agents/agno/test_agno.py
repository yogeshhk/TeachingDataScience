"""
Tests for the Agno agent scripts.
Offline: the LM Studio server is mocked, so no local model server or network is needed.
"""
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))


def fake_completion(text):
    """An OpenAI chat completion object, as LM Studio would return it."""
    from openai.types.chat import ChatCompletion

    return ChatCompletion.model_validate({
        "id": "test", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


class TestAgnoImports:
    def test_agno_package_importable(self):
        import agno
        assert agno is not None

    def test_agno_agent_importable(self):
        from agno.agent import Agent
        assert Agent is not None

    def test_agno_models_importable(self):
        try:
            from agno.models.lmstudio import LMStudio
            assert LMStudio is not None
        except ImportError:
            pytest.skip("LMStudio model not available in this agno version")


class TestWebSearchAgent:
    def test_web_search_agent_module_structure(self):
        """Verify web_search_agent.py can be located without running it."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "web_search_agent", os.path.join(HERE, "web_search_agent.py"))
        assert spec is not None

    def test_python_file_is_valid_syntax(self):
        import ast
        for fname in ["reasoning_agent.py", "trial_agent.py", "web_search_agent.py", "local_model.py"]:
            with open(os.path.join(HERE, fname), encoding="utf-8") as f:
                source = f.read()
            try:
                ast.parse(source)
            except SyntaxError as e:
                pytest.fail(f"{fname} has syntax error: {e}")

    def test_builds_with_search_tool(self):
        import web_search_agent
        agent = web_search_agent.build_agent()
        names = [type(t).__name__ for t in agent.tools]
        assert names == ["DuckDuckGoTools"]


class TestRagAgentStub:
    def test_rag_agent_file_exists(self):
        assert os.path.exists(os.path.join(HERE, "rag_agent.py"))

    def test_rag_agent_is_valid_python(self):
        import ast
        with open(os.path.join(HERE, "rag_agent.py"), encoding="utf-8") as f:
            ast.parse(f.read())


class TestLocalModel:
    def test_defaults(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        import local_model
        model = local_model.make_model()
        assert model.id == "qwen/qwen3-1.7b"
        assert model.base_url == "http://localhost:1234/v1"
        assert model.api_key == "lm-studio"

    def test_environment_overrides(self, monkeypatch):
        monkeypatch.setenv("LLM_BASE_URL", "http://example.invalid:9999/v1")
        monkeypatch.setenv("LLM_MODEL", "some/other-model")
        import local_model
        model = local_model.make_model()
        assert model.id == "some/other-model"
        assert model.base_url == "http://example.invalid:9999/v1"


class TestAgentsBuild:
    def test_reasoning_agent_tools(self):
        import reasoning_agent
        agent = reasoning_agent.build_agent()
        names = sorted(type(t).__name__ for t in agent.tools)
        assert names == ["ReasoningTools", "YFinanceTools"]

    def test_trial_agent_runs_on_mocked_server(self):
        from agno.models.lmstudio import LMStudio
        import trial_agent

        client = MagicMock()
        client.chat.completions.create.return_value = fake_completion("Python is a programming language.")
        agent = trial_agent.build_agent()
        with patch.object(LMStudio, "get_client", return_value=client):
            out = agent.run("what is Python?")
        assert out.content == "Python is a programming language."
        sent = client.chat.completions.create.call_args.kwargs
        assert sent["model"] == "qwen/qwen3-1.7b"
        assert any("what is Python?" in str(m.get("content")) for m in sent["messages"])
