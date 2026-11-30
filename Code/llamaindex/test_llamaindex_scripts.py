"""Offline tests for the LlamaIndex example scripts: mock LLM and mock embeddings, no network."""
import asyncio
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = [
    "local_models.py",
    "cookbook_llama3_with_groq.py",
    "docs_llamaindex_building_agent.py",
    "docs_llamaindex_prompts.py",
    "docs_llamaindex_using_llms.py",
    "docx_llamaindex_text2sql_quide.py",
    "llamaindex_deep_research_agent.py",
    "opensource_example.py",
    "opensource_settings.py",
    "tylerprogramming - 01 - get it running.py",
    "tylerprogramming - 02 - chatengine.py",
    "tylerprogramming - 03 - chatbot.py",
    "tylerprogramming - 04 - rag pipeline.py",
    "tylerprogramming - 05 - observability.py",
    "tylerprogramming - 06 - basic agent.py",
    "tylerprogramming - 07 - llama parse.py",
    os.path.join("data", "docs_llamaindex_text2sql_wikiquestions.py"),
]


def load(relpath):
    """Import a script by path (several file names contain spaces)."""
    path = os.path.join(HERE, relpath)
    name = "script_" + "".join(c if c.isalnum() else "_" for c in relpath)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mocked_configure(llm=None, embed_model=None):
    from llama_index.core import MockEmbedding, Settings
    from llama_index.core.llms import MockLLM

    Settings.llm = llm or MockLLM(max_tokens=16)
    Settings.embed_model = embed_model or MockEmbedding(embed_dim=8)
    return Settings.llm, Settings.embed_model


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "essay.txt").write_text("The design goals are speed, safety and simplicity.", encoding="utf-8")
    return d


@pytest.mark.parametrize("relpath", SCRIPTS)
def test_script_imports_without_side_effects(relpath, capsys):
    load(relpath)
    assert capsys.readouterr().out == ""


def test_local_models_defaults(monkeypatch):
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    llm = load("local_models.py").get_llm()
    assert llm.model == "qwen/qwen3-1.7b"
    assert llm.api_base == "http://localhost:1234/v1"
    assert llm.metadata.is_chat_model and llm.metadata.is_function_calling_model


def test_local_models_env_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "other/model")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:9999/v1")
    llm = load("local_models.py").get_llm()
    assert (llm.model, llm.api_base) == ("other/model", "http://localhost:9999/v1")


def test_configure_settings_uses_given_models(mock_settings):
    from llama_index.core import MockEmbedding, Settings
    from llama_index.core.llms import MockLLM

    llm, embed = MockLLM(), MockEmbedding(embed_dim=4)
    assert load("local_models.py").configure_settings(llm=llm, embed_model=embed) == (llm, embed)
    assert Settings.llm is llm and Settings.embed_model is embed


def test_opensource_settings_builds_both_clients():
    m = load("opensource_settings.py")
    assert type(m.build_llm("openai_like")).__name__ == "OpenAILike"
    assert type(m.build_llm("lmstudio")).__name__ == "LMStudio"


def test_prompts_with_mock_llm():
    from llama_index.core.llms import MockLLM

    text, chat = load("docs_llamaindex_prompts.py").main(llm=MockLLM())
    assert "components of AI" in text and chat


def test_using_llms_tool_function():
    m = load("docs_llamaindex_using_llms.py")
    assert m.generate_song("Song", "Artist") == {"name": "Song", "artist": "Artist"}


@pytest.mark.parametrize("relpath", ["cookbook_llama3_with_groq.py", "tylerprogramming - 06 - basic agent.py"])
def test_react_agents_build_and_tools_work(relpath):
    m = load(relpath)
    agent = m.build_agent(m.get_llm())
    assert type(agent).__name__ == "ReActAgent"
    assert m.multiply(3, 4) == 12 and m.add(2, 2) == 4 and m.subtract(5, 1) == 4 and m.divide(8, 2) == 4


def test_function_agent_builds():
    m = load("docs_llamaindex_building_agent.py")
    assert type(m.build_agent(m.get_llm())).__name__ == "FunctionAgent"
    assert m.multiply(2, 4) == 8 and m.add(20, 8) == 28


def test_deep_research_set_name_writes_state():
    m = load("llamaindex_deep_research_agent.py")
    assert type(m.build_workflow(m.get_llm())).__name__ == "AgentWorkflow"

    class Store:
        def __init__(self):
            self.data = {"state": {"name": "unset"}}

        async def get(self, key, default=None):
            return self.data.get(key, default)

        async def set(self, key, value):
            self.data[key] = value

    class Ctx:
        store = Store()

    ctx = Ctx()
    assert asyncio.run(m.set_name(ctx, "Asha")) == "Name set to Asha"
    assert ctx.store.data["state"]["name"] == "Asha"


def test_text2sql_database():
    m = load("docx_llamaindex_text2sql_quide.py")
    engine, table, sql_database = m.build_database()
    with engine.connect() as conn:
        assert conn.execute(table.select()).fetchall().__len__() == 4
    assert "city_stats" in sql_database.get_usable_table_names()


def test_wikiquestions_helpers():
    import pandas as pd
    from sqlalchemy import MetaData, create_engine
    from llama_index.core import SQLDatabase
    from llama_index.core.objects import SQLTableSchema

    m = load(os.path.join("data", "docs_llamaindex_text2sql_wikiquestions.py"))
    assert m.sanitize_column_name("Year of birth") == "Year_of_birth"
    assert m.parse_response_to_sql("SQLQuery: SELECT 1\nSQLResult: 1") == "SELECT 1"
    engine = create_engine("sqlite:///:memory:")
    m.create_table_from_dataframe(pd.DataFrame({"Team name": ["A", "B"], "wins": [3, 1]}), "teams", engine, MetaData())
    ctx = m.get_table_context_str(SQLDatabase(engine), [SQLTableSchema(table_name="teams", context_str="Wins per team")])
    assert "Team_name" in ctx and "Wins per team" in ctx


@pytest.mark.parametrize("relpath", ["tylerprogramming - 01 - get it running.py", "opensource_example.py"])
def test_query_scripts_end_to_end(relpath, docs_dir, mock_settings, monkeypatch):
    m = load(relpath)
    if hasattr(m, "configure_settings"):
        monkeypatch.setattr(m, "configure_settings", mocked_configure)
    else:
        import opensource_settings

        monkeypatch.setattr(opensource_settings, "configure", lambda *a, **k: mocked_configure())
    assert str(m.main(str(docs_dir))).strip() != ""


def test_chat_engine_builds(docs_dir, mock_settings, monkeypatch):
    m = load("tylerprogramming - 02 - chatengine.py")
    monkeypatch.setattr(m, "configure_settings", mocked_configure)
    engine = m.build_chat_engine(str(docs_dir), chat_mode="condense_question")
    assert str(engine.chat("What are the design goals?")).strip() != ""


def test_rag_pipeline_with_chroma(docs_dir, tmp_path, mock_settings):
    m = load("tylerprogramming - 04 - rag pipeline.py")
    index = m.build_index(str(docs_dir), db_path=str(tmp_path / "chroma"), collection="testdocs")
    engine = m.build_query_engine(index, top_k=2, cutoff=-1.0)
    assert engine.query("design goals?") is not None
    # second call loads from the stored vectors
    assert m.build_index(str(docs_dir), db_path=str(tmp_path / "chroma"), collection="testdocs") is not None


def test_observability_persists_and_reloads(docs_dir, tmp_path, mock_settings, monkeypatch):
    monkeypatch.delenv("PHOENIX_API_KEY", raising=False)
    import llama_index.core

    m = load("tylerprogramming - 05 - observability.py")
    assert m.enable_tracing() == "simple"
    llama_index.core.global_handler = None
    store = tmp_path / "storage"
    m.load_or_build(str(docs_dir), str(store))
    assert store.is_dir()
    assert m.load_or_build(str(docs_dir), str(store)) is not None
