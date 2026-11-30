"""Offline import and smoke tests for the LangGraph example scripts (fake model, no network)."""
import importlib.util
import os

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    "agentcon_workflow_automation.py",
    "codebasics_8_HITL.py",
    "keerti_youtube_introduction.py",
    "langgraph_multiagent.py",
    "langgraph_rajibdeb_01_how_to_langgraph_example_01.py",
    "langgraph_rajibdeb_01_how_to_use_crewai_to_solve_math.py",
    "langgraph_rajibdeb_01_how_to_use_crew_ai_for_image_understanding.py",
    "langgraph_rajibdeb_03_how_to_persist_shared_state_lg.py",
    "multiagent_core.py",
    os.path.join("langgraphgroq", "graph.py"),
]


class FakeChat(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def fake(*replies):
    return FakeChat(messages=iter([r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies]))


def load(relpath):
    path = os.path.join(HERE, relpath)
    name = "script_" + "".join(c if c.isalnum() else "_" for c in relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relpath", SCRIPTS)
def test_script_imports_without_side_effects(relpath, capsys):
    load(relpath)
    assert capsys.readouterr().out == ""


def test_agentcon_routes_spam_and_drafts_reply():
    m = load("agentcon_workflow_automation.py")
    result, spam = m.main(llm=fake("legitimate", "Dear sender, happy to meet.", "spam"))
    assert result["is_spam"] is False and result["draft_response"] == "Dear sender, happy to meet."
    assert spam["is_spam"] is True and spam["draft_response"] == ""


def test_keerti_screening_routes():
    m = load("keerti_youtube_introduction.py")
    assert m.main(llm=fake("Senior-level", "No Match"))["response"].startswith("Candidate has senior-level")
    app = m.build_app(fake("Entry-level", "Match"))
    assert "shortlisted" in m.run_candidate_screening(app, "Python, 1 year")["response"]


def test_hitl_interrupt_and_resume():
    m = load("codebasics_8_HITL.py")
    buy = AIMessage(content="", tool_calls=[{"name": "buy_stocks", "id": "b1",
                                              "args": {"symbol": "MSFT", "quantity": 10, "total_price": 2003.0}}])
    price = AIMessage(content="", tool_calls=[{"name": "get_stock_price", "id": "p1", "args": {"symbol": "MSFT"}}])
    llm = fake(price, "10 MSFT cost 2003.", buy, "Purchase done.")
    state = m.main(llm=llm, ask=lambda prompt: "yes")
    tool_texts = [msg.content for msg in state["messages"] if msg.type == "tool"]
    assert any("You bought 10 shares of MSFT" in t for t in tool_texts)
    assert state["messages"][-1].content == "Purchase done."


def test_rajibdeb_linear_graph():
    m = load("langgraph_rajibdeb_01_how_to_langgraph_example_01.py")
    msgs = m.main()["messages"]
    assert isinstance(msgs[0], HumanMessage) and len(msgs) == 5
    assert msgs[-1] == "Here is the India news from FOX"


def test_rajibdeb_persisted_thread_remembers():
    m = load("langgraph_rajibdeb_03_how_to_persist_shared_state_lg.py")
    llm = fake("Hello Ravi", "Your name is Ravi", "Who are you?")
    app = m.build_app(llm)
    m.ask(app, "I am Ravi", session_id="a")
    assert m.ask(app, "What is my name?", session_id="a") == "Your name is Ravi"
    state = app.get_state({"configurable": {"thread_id": "a"}})
    assert len(state.values["messages"]) == 4
    m.ask(app, "Hi", session_id="b")
    assert len(app.get_state({"configurable": {"thread_id": "b"}}).values["messages"]) == 2


def test_langgraphgroq_graph(monkeypatch):
    m = load(os.path.join("langgraphgroq", "graph.py"))
    monkeypatch.setattr(m, "model", fake("Bright."))
    assert m.workflow.invoke({"question": "AI future in India.", "answer": ""})["answer"] == "Bright."
    assert m.model is not None
