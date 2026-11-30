"""
Offline smoke tests for the opendataloader-pdf tutorials.

Every tutorial must import without converting anything; the LangChain helpers of the RAG tutorial run on fakes. One
real conversion runs only when Java is on PATH (opendataloader-pdf calls a Java engine); otherwise it is skipped.
"""
import importlib.util
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
TUTORIALS = sorted(p.name for p in HERE.glob("tutorial_*.py"))


def load(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3], HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ten_tutorials_found():
    assert len(TUTORIALS) == 10


@pytest.mark.parametrize("filename", TUTORIALS)
def test_import_has_no_side_effects(filename, monkeypatch):
    import opendataloader_pdf

    def fail(*args, **kwargs):
        raise AssertionError("convert called at import time")

    monkeypatch.setattr(opendataloader_pdf, "convert", fail)
    out_dirs_before = {p.name for p in (HERE / "output").glob("*")} if (HERE / "output").exists() else set()
    module = load(filename)
    assert callable(module.main)
    out_dirs_after = {p.name for p in (HERE / "output").glob("*")} if (HERE / "output").exists() else set()
    assert out_dirs_after == out_dirs_before  # no output folder created at import


def test_sample_pdfs_present():
    for name in ["sample.pdf", "table.pdf", "scanned.pdf", "NVIDIAAn.pdf",
                 "Systems Thinking in 25 Words or Less.pdf", "Systems Thinking Four Key Questions.pdf"]:
        assert (HERE / "data" / name).exists(), name


class TestRagHelpers:
    def test_split_and_retrieve_with_fake_embeddings(self):
        from langchain_core.documents import Document
        from langchain_core.embeddings import DeterministicFakeEmbedding

        mod = load("tutorial_10_langchain_rag.py")
        docs = [Document(page_content="Systems thinking looks at wholes. " * 40, metadata={"source": "a.pdf"})]
        chunks = mod.split_documents(docs, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1
        retriever = mod.build_retriever(chunks, DeterministicFakeEmbedding(size=16), k=2)
        assert len(retriever.invoke("What is systems thinking?")) == 2

    def test_answer_strips_think(self):
        from langchain_core.documents import Document

        mod = load("tutorial_10_langchain_rag.py")

        class FakeLLM:
            def invoke(self, prompt):
                assert "Context:" in prompt and "wholes" in prompt
                return SimpleNamespace(content="<think>hm</think> It studies wholes.")

        assert mod.answer("q?", [Document(page_content="wholes")], FakeLLM()) == "It studies wholes."

    def test_make_llm_defaults(self, monkeypatch):
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        llm = load("tutorial_10_langchain_rag.py").make_llm()
        assert llm.model_name == "qwen/qwen3-1.7b"


@pytest.mark.skipif(shutil.which("java") is None, reason="Java not on PATH (opendataloader-pdf needs Java 11+)")
def test_real_markdown_conversion(tmp_path):
    import opendataloader_pdf

    pdf = HERE / "data" / "Systems Thinking in 25 Words or Less.pdf"
    opendataloader_pdf.convert(input_path=[str(pdf)], output_dir=str(tmp_path), format="markdown")
    md = tmp_path / (pdf.stem + ".md")
    assert md.exists() and md.read_text(encoding="utf-8").strip()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
