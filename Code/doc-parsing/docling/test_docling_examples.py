"""
Offline smoke tests for the Docling examples: every script imports without converting anything, and the small pieces
(QA chain, loaders, table export, LLM defaults) run with fakes. No model download, no LLM call.
"""
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SCRIPTS = [
    "AI-Engineer-Skool_booktutor.py",
    "docling_book_loader.py",
    "docling_examples_custom_conversion.py",
    "docling_examples_langchain.py",
    "docling_examples_ragwithllamaindex.py",
    "docling_examples_scanned_pdfs.py",
    "docling_examples_simple_conversion.py",
    "docling_examples_table_export.py",
    "docling_examples_tables.py",
]


def load(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3].replace("-", "_"), HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("filename", SCRIPTS)
def test_script_imports_without_side_effects(filename, monkeypatch):
    """Importing must not convert a document or create scratch output."""
    import docling.document_converter as dc

    monkeypatch.setattr(dc.DocumentConverter, "convert", MagicMock(side_effect=AssertionError("convert at import")))
    module = load(filename)
    assert hasattr(module, "main") or hasattr(module, "BookQASystem")


def test_sample_data_present():
    for name in ["sample.pdf", "table.pdf", "scanned.pdf", "NVIDIAAn.pdf"]:
        assert (HERE / "data" / name).exists(), name


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.replies.pop(0))


class FakeRetriever:
    def __init__(self, texts):
        self.texts = texts
        self.queries = []

    def invoke(self, query):
        from langchain_core.documents import Document

        self.queries.append(query)
        return [Document(page_content=t) for t in self.texts]


class TestConversationalQA:
    def test_first_question_no_condense(self):
        from docling_book_loader import ConversationalQA

        llm = FakeLLM(["<think>x</think>Forty-two."])
        retriever = FakeRetriever(["The answer is 42."])
        out = ConversationalQA(llm, retriever).invoke({"question": "What is it?", "chat_history": [],
                                                      "book_name": "b.pdf"})
        assert out["answer"] == "Forty-two."
        assert retriever.queries == ["What is it?"]
        assert "The answer is 42." in llm.prompts[0] and "b.pdf" in llm.prompts[0]
        assert len(out["source_documents"]) == 1

    def test_follow_up_is_condensed(self):
        from docling_book_loader import ConversationalQA

        llm = FakeLLM(["What is the capital of France?", "Paris."])
        retriever = FakeRetriever(["Paris is the capital."])
        out = ConversationalQA(llm, retriever).invoke(
            {"question": "And its capital?", "chat_history": [("Tell me about France", "A country.")]})
        assert retriever.queries == ["What is the capital of France?"]
        assert out["answer"] == "Paris."
        assert "Tell me about France" in llm.prompts[0]


class TestBookQASystem:
    def test_ask_requires_chain(self):
        from docling_book_loader import BookQASystem

        with pytest.raises(ValueError):
            BookQASystem().ask_question("q", "b")

    def test_history_kept(self):
        from docling_book_loader import BookQASystem

        qa = BookQASystem()
        qa.qa_chain = MagicMock()
        qa.qa_chain.invoke.return_value = {"answer": "A", "source_documents": []}
        qa.ask_question("Q", "book")
        assert qa.chat_history == [("Q", "A")]
        qa.reset_chat_history()
        assert qa.chat_history == []

    def test_make_llm_defaults(self, monkeypatch):
        from docling_book_loader import make_llm

        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        llm = make_llm()
        assert llm.model_name == "qwen/qwen3-1.7b"
        assert str(llm.openai_api_base).startswith("http://localhost:1234/v1")


def fake_conversion(markdown="# Title\n\nBody text."):
    result = MagicMock()
    result.document.export_to_markdown.return_value = markdown
    converter = MagicMock()
    converter.convert.return_value = result
    return converter


def test_book_loader_with_fake_converter():
    from docling_book_loader import DoclingBookLoader

    docs = DoclingBookLoader("x.pdf", converter=fake_conversion()).load()
    assert docs[0].page_content.startswith("# Title")
    assert docs[0].metadata["source"] == "x.pdf"


def test_langchain_example_chain_with_fakes():
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.runnables import RunnableLambda

    mod = load("docling_examples_langchain.py")
    docs = mod.DoclingPDFLoader("a.pdf", converter=fake_conversion("contract text")).load()
    assert docs[0].page_content == "contract text"
    retriever = RunnableLambda(lambda q: docs)
    chain = mod.build_rag_chain(retriever, FakeListChatModel(responses=["Duties are listed."]))
    assert chain.invoke("Explain Duties?") == "Duties are listed."


def test_llamaindex_example_with_mocks():
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.core.llms import MockLLM

    mod = load("docling_examples_ragwithllamaindex.py")
    documents = mod.docling_markdown_documents("x.pdf", converter=fake_conversion("# Outlook\n\nRevenue up."))
    engine = mod.build_query_engine(documents, MockEmbedding(embed_dim=8), MockLLM())
    assert engine.query("outlook?").source_nodes


def test_export_tables(tmp_path):
    import pandas as pd

    mod = load("docling_examples_tables.py")
    table = MagicMock()
    table.export_to_dataframe.return_value = pd.DataFrame({"a": [1], "b": [2]})
    table.export_to_html.return_value = "<table></table>"
    conv = MagicMock()
    conv.input.file.stem = "doc"
    conv.document.tables = [table]
    written = mod.export_tables(conv, tmp_path)
    assert [p.name for p in written] == ["doc-table-1.csv", "doc-table-1.html"]
    assert (tmp_path / "doc-table-1.html").read_text(encoding="utf-8") == "<table></table>"


def test_table_api_accepts_doc_argument():
    """The examples pass doc= to the table exporters (current docling-core API)."""
    from docling_core.types.doc import TableItem

    assert "doc" in inspect.signature(TableItem.export_to_dataframe).parameters
    assert "doc" in inspect.signature(TableItem.export_to_html).parameters


def test_scratch_folder_ignored():
    assert "scratch/" in (HERE / ".gitignore").read_text(encoding="utf-8")


def test_no_old_langchain_imports():
    for name in SCRIPTS + ["streamlit_app.py"]:
        text = (HERE / name).read_text(encoding="utf-8")
        assert "langchain.chains" not in text and "langchain.text_splitter" not in text, name
