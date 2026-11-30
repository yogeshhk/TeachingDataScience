"""Offline tests for multiagent_core.py: a scripted fake model and a fake search, no network."""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import multiagent_core as core


class FakeChat(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def fake(*replies):
    return FakeChat(messages=iter(replies))


def call(name, args, cid="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}])


def test_tool_functions():
    assert core.toggle_case("LangGraph 1") == "lANGgRAPH 1"
    assert core.sort_string("dcba") == "abcd"


def test_tools_have_expected_names_and_use_injected_search():
    tools = core.build_tools(search=lambda q: f"results for {q}")
    assert [t.name for t in tools] == ["Search", "Toggle_Case", "Sort_String"]
    assert tools[0].invoke({"query": "news"}) == "results for news"


def test_run_returns_final_answer_after_tool_call():
    app = core.MultiAgentApp(llm=fake(call("Sort_String", {"string": "cab"}), AIMessage(content="abc")),
                             search=lambda q: "unused")
    assert app.run("sort cab") == "abc"


def test_stream_yields_model_and_tool_steps():
    searched = []
    app = core.MultiAgentApp(
        llm=fake(call("Search", {"query": "weather Pune"}), AIMessage(content="Sunny.")),
        search=lambda q: searched.append(q) or "Sunny in Pune",
    )
    steps = list(app.stream("weather in Pune?"))
    assert searched == ["weather Pune"]
    kinds = [s.kind for s in steps]
    assert kinds == ["ai", "tool", "ai"]
    assert steps[0].tool_calls[0]["name"] == "Search"
    assert steps[1].content == "Sunny in Pune"
    assert steps[-1].content == "Sunny."


def test_core_has_no_ui_import():
    import inspect

    source = inspect.getsource(core)
    assert "import streamlit" not in source and "from streamlit" not in source
