"""Offline tests for the LangChain example scripts: every model call is a scripted fake, no network."""
import importlib

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

SCRIPTS = [
    "local_llm",
    "langchain_helloworld",
    "langchain_marcus",
    "langchain_memory",
    "langchain_v1_agent",
    "langchain_v1_createagent",
    "langchain_v1_lcel",
    "langchain_v1_memory",
    "langchain_v1_models",
    "langchain_v1_ner",
    "langchain_v1_prompts",
    "langchain_v1_rag",
    "langchain_v1_senitmentanalysis",
]


class FakeChat(GenericFakeChatModel):
    """Fake chat model that also accepts bind_tools (needed by create_agent)."""

    def bind_tools(self, tools, **kwargs):
        return self


def fake(*replies):
    return FakeChat(messages=iter([r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies]))


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_imports_without_side_effects(name, capsys):
    importlib.import_module(name)
    assert capsys.readouterr().out == ""   # nothing runs at import time


def test_local_llm_defaults(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    import local_llm

    llm = local_llm.get_llm()
    assert llm.model_name == "qwen/qwen3-1.7b"
    assert str(llm.openai_api_base).rstrip("/") == "http://localhost:1234/v1"


def test_local_llm_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some/other-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:9999/v1")
    import local_llm

    llm = local_llm.get_llm()
    assert llm.model_name == "some/other-model"
    assert str(llm.openai_api_base).rstrip("/") == "http://localhost:9999/v1"


@pytest.mark.parametrize("name", ["langchain_helloworld", "langchain_v1_ner", "langchain_v1_senitmentanalysis"])
def test_simple_chains(name):
    mod = importlib.import_module(name)
    assert mod.main(llm=fake("Positive")) == "Positive"


def test_prompts_two_chains():
    import langchain_v1_prompts as m

    assert m.main(llm=fake("one", "two")) == ("one", "two")


def test_lcel_stream_async_batch():
    import langchain_v1_lcel as m

    replies = ["a b", "c d", "e f", "x", "y", "z"]
    assert m.main(llm=fake(*replies)) == ["x", "y", "z"]


def test_memory_with_message_history():
    import langchain_memory as m

    store = {}
    chain = m.build_chain(fake("GPE = mgh", "A unit of energy"), store)
    cfg = {"configurable": {"session_id": "s"}}
    chain.invoke({"question": "q1"}, config=cfg)
    assert chain.invoke({"question": "q2"}, config=cfg) == "A unit of energy"
    assert len(store["s"].messages) == 4


def test_v1_memory_saves_turns():
    import langchain_v1_memory as m

    history = m.main(llm=fake("Hello Alice", "Your name is Alice"))
    assert [msg.content for msg in history.messages][-1] == "Your name is Alice"
    assert len(history.messages) == 4


def tool_call(city="Pune"):
    return AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {"city": city}, "id": "c1"}])


def test_v1_agent_calls_tool():
    import langchain_v1_agent as m

    out = m.main(llm=fake(tool_call(), "It is sunny in Pune."))
    tool_msgs = [x for x in out["messages"] if isinstance(x, ToolMessage)]
    assert tool_msgs and "Pune" in tool_msgs[0].content
    assert out["messages"][-1].content == "It is sunny in Pune."


def test_v1_createagent_returns_tool_output():
    import langchain_v1_createagent as m

    assert m.main(llm=fake(tool_call(), "done")) == "It's always sunny in Pune!"


def test_v1_models_conversation():
    import langchain_v1_models as m

    assert m.main(model=fake("J'adore creer des applications.")).content.startswith("J'adore")


def test_v1_rag_chain_with_fake_retriever():
    import langchain_v1_rag as m

    retriever = RunnableLambda(lambda q: [Document(page_content="AutoGen Studio"), Document(page_content="agents")])
    assert m.main(llm=fake("It is about AutoGen Studio."), retriever=retriever) == "It is about AutoGen Studio."
    assert m.format_docs([Document(page_content="a"), Document(page_content="b")]) == "a\n\nb"


def test_marcus_index_and_query(tmp_path):
    from llama_index.core import MockEmbedding
    from llama_index.core.llms import MockLLM

    import langchain_marcus as m

    (tmp_path / "book.txt").write_text("Gravity pulls objects toward the earth.", encoding="utf-8")
    m.configure(llm=MockLLM(max_tokens=8), embed_model=MockEmbedding(embed_dim=8))
    index = m.construct_index(str(tmp_path), persist_dir=str(tmp_path / "index"))
    assert (tmp_path / "index").is_dir()
    reloaded = m.load_index(str(tmp_path / "index"))
    assert str(reloaded.as_query_engine().query("What does gravity do?")).strip() != ""
    assert index is not None
