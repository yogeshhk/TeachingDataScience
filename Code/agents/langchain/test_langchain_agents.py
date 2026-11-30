"""
Offline tests for the LangChain folder: the CAMEL role-play core, its Streamlit page and the smolagents script.
Every model is a fake, and network calls are mocked.
"""
import ast
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

import camel_core  # noqa: E402


class RecordingFakeChat(FakeListChatModel):
    """A fake chat model that also records every message list it is sent."""
    seen: list = []

    def invoke(self, input, config=None, **kwargs):
        self.seen.append(list(input))
        return super().invoke(input, config, **kwargs)


def factory_with(responses_by_temperature):
    """A model_factory that hands out fake models; temperature 1.0 is the task specifier."""
    made = []

    def factory(temperature):
        model = RecordingFakeChat(responses=list(responses_by_temperature[temperature]), seen=[])
        made.append(model)
        return model

    factory.made = made
    return factory


class TestCoreHasNoUI:
    def test_core_does_not_import_streamlit(self):
        with open(os.path.join(HERE, "camel_core.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert "streamlit" not in imported
        assert "langchain" not in imported  # only the 1.x split packages (langchain_core, langchain_openai)


class TestCamelAgent:
    def test_step_keeps_history(self):
        model = FakeListChatModel(responses=["first", "second"])
        agent = camel_core.CAMELAgent(camel_core.SystemMessage(content="sys"), model)
        assert agent.step(camel_core.HumanMessage(content="hi")).content == "first"
        agent.step(camel_core.HumanMessage(content="again"))
        assert [m.content for m in agent.stored_messages] == ["sys", "hi", "first", "again", "second"]
        assert [m.content for m in agent.reset()] == ["sys"]

    def test_system_messages_name_both_roles(self):
        a_msg, u_msg = camel_core.get_sys_msgs("Accountant", "Entrepreneur", "file taxes")
        assert "you are a Accountant" in a_msg.content
        assert "Entrepreneur" in u_msg.content and "file taxes" in u_msg.content
        assert camel_core.TASK_DONE in u_msg.content


class TestRolePlay:
    def test_specify_task_fills_prompt(self):
        factory = factory_with({1.0: ["Prepare the 2030 return."]})
        session = camel_core.CamelRolePlay("Accountant", "Entrepreneur", "taxes", word_limit=42,
                                           model_factory=factory)
        assert session.specify_task() == "Prepare the 2030 return."
        prompt = factory.made[0].seen[0][-1].content
        assert "Accountant" in prompt and "Entrepreneur" in prompt and "42 words" in prompt

    def test_runs_until_turn_limit(self):
        factory = factory_with({
            1.0: ["specified"],
            0.2: ["Solution: ok. Next request."] * 10,
        })
        session = camel_core.CamelRolePlay("A", "U", "t", model_factory=factory)
        turns = session.run(chat_turn_limit=3)
        assert len(turns) == 3
        assert all(isinstance(t, camel_core.Turn) for t in turns)

    def test_stops_when_task_done(self):
        # model 1: specifier; model 2: assistant; model 3: user (in creation order)
        responses = iter([["specified"],
                          ["Solution: intro", "Solution: step one. Next request.", "unused"],
                          ["Instruction: do step one\nInput: None", camel_core.TASK_DONE, "unused"]])

        def factory(temperature):
            return FakeListChatModel(responses=next(responses))

        session = camel_core.CamelRolePlay("A", "U", "t", model_factory=factory)
        turns = session.run(chat_turn_limit=5)
        assert len(turns) == 2
        assert turns[0].user.startswith("Instruction: do step one")
        assert turns[0].assistant == "Solution: step one. Next request."
        assert turns[-1].user == camel_core.TASK_DONE

    def test_default_model_settings(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        model = camel_core.make_chat_model(0.5)
        assert model.model_name == "qwen/qwen3-1.7b"
        assert str(model.openai_api_base).startswith("http://localhost:1234/v1")
        assert model.temperature == 0.5


class TestStreamlitPage:
    def test_page_runs_with_fake_models(self, monkeypatch):
        from streamlit.testing.v1 import AppTest

        def factory(temperature):
            return FakeListChatModel(responses=["Instruction: x\nInput: None", "Solution: y. Next request."])

        monkeypatch.setattr(camel_core, "make_chat_model", factory)
        at = AppTest.from_file(os.path.join(HERE, "langchain_camel_agent.py"), default_timeout=60)
        at.run()
        assert not at.exception
        at.sidebar.number_input[1].set_value(2)
        at.sidebar.button[0].click().run()
        assert not at.exception
        assert len(at.info) == 2 and len(at.success) == 2


class TestSmolagentsScript:
    def test_build_agent_has_tools(self):
        import langchain_transformer_agents as m
        agent = m.build_agent(model=MagicMock())
        assert {"cat_fetcher", "web_page_text", "final_answer"} <= set(agent.tools)

    def test_default_model_settings(self, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        import langchain_transformer_agents as m
        model = m.make_model()
        assert model.model_id == "qwen/qwen3-1.7b"

    def test_web_page_tool_offline(self):
        import langchain_transformer_agents as m
        page = MagicMock(text="<html><script>x()</script><body><h1>Title</h1><p>Body text</p></body></html>")
        with patch("requests.get", return_value=page):
            out = m.WebPageText().forward("http://example.invalid")
        assert "Title" in out and "Body text" in out and "x()" not in out

    def test_agent_run_with_fake_model(self):
        from smolagents import ChatMessage, Model
        from smolagents.models import MessageRole
        import langchain_transformer_agents as m

        class FakeModel(Model):
            def generate(self, messages, stop_sequences=None, response_format=None,
                         tools_to_call_from=None, **kwargs):
                return ChatMessage(role=MessageRole.ASSISTANT,
                                   content="Thought: done.\n<code>\nfinal_answer('fake answer')\n</code>")

        agent = m.build_agent(model=FakeModel(model_id="fake"))
        agent.logger.level = 0
        assert agent.run("say hi") == "fake answer"
