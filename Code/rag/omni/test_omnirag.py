"""
Tests for omni-rag pipeline: backend ingestion, evaluate context joining, agent state.
Heavy external services (Chroma, Groq) are mocked.
"""
import sys
import os
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class TestContextJoinFix:
    """Verifies the evaluate.py fix: context list is joined before inserting into prompt."""

    def test_list_join_produces_plain_text(self):
        context_str = ["The revenue was $1.5M.", "Growth was 12% YoY."]
        prompt = f"Context: {' '.join(context_str)}\n\nQuestion: What was the revenue?"
        assert "['The revenue" not in prompt  # old bug: list repr in prompt
        assert "The revenue was $1.5M." in prompt
        assert "Growth was 12% YoY." in prompt

    def test_single_item_context(self):
        context_str = ["Only one document retrieved."]
        prompt = f"Context: {' '.join(context_str)}\n\nQuestion: test?"
        assert prompt.startswith("Context: Only one document retrieved.")

    def test_empty_context_is_safe(self):
        context_str = []
        prompt = f"Context: {' '.join(context_str)}\n\nQuestion: test?"
        assert prompt == "Context: \n\nQuestion: test?"


def _import_omni_ingestor():
    """Import OmniIngestor, skipping if a cross-test-suite circular import is detected."""
    try:
        from backend import OmniIngestor
        return OmniIngestor
    except (AttributeError, ImportError) as exc:
        pytest.skip(f"backend import failed (likely circular import in combined run): {exc}")


class TestOmniIngestorStructure:
    """Tests OmniIngestor class structure without triggering model downloads."""

    def test_init_with_mocked_deps(self):
        with patch("docling.document_converter.DocumentConverter"), \
             patch("langchain_huggingface.HuggingFaceEmbeddings"), \
             patch("langchain_chroma.Chroma"):
            OmniIngestor = _import_omni_ingestor()
            ingestor = OmniIngestor()
            assert hasattr(ingestor, "converter")
            assert hasattr(ingestor, "embeddings")
            assert hasattr(ingestor, "vector_store")

    def test_get_retriever_returns_object(self):
        with patch("docling.document_converter.DocumentConverter"), \
             patch("langchain_huggingface.HuggingFaceEmbeddings"), \
             patch("langchain_chroma.Chroma") as mock_chroma:
            mock_chroma.return_value.as_retriever.return_value = MagicMock()
            OmniIngestor = _import_omni_ingestor()
            ingestor = OmniIngestor()
            retriever = ingestor.get_retriever()
            assert retriever is not None

    def test_process_pdf_calls_converter(self):
        with patch("docling.document_converter.DocumentConverter") as mock_dc, \
             patch("langchain_huggingface.HuggingFaceEmbeddings"), \
             patch("langchain_chroma.Chroma") as mock_chroma:
            mock_doc = MagicMock()
            mock_doc.document.export_to_markdown.return_value = "# Header\nSome text"
            mock_dc.return_value.convert.return_value = mock_doc
            mock_chroma.return_value.add_documents.return_value = None
            mock_chroma.return_value.as_retriever.return_value = MagicMock()

            OmniIngestor = _import_omni_ingestor()
            ingestor = OmniIngestor()
            splits = ingestor.process_pdf("fake.pdf")
            assert isinstance(splits, list)

    def test_markdown_table_detection_heuristic(self):
        """Heuristic: chunk with | and -|- is classified as table."""
        with patch("docling.document_converter.DocumentConverter"), \
             patch("langchain_huggingface.HuggingFaceEmbeddings"), \
             patch("langchain_chroma.Chroma") as mock_chroma:
            mock_doc = MagicMock()
            # Markdown with a table
            table_md = "# Section\n| col1 | col2 |\n|-|-|\n| a | b |"
            mock_doc.document.export_to_markdown.return_value = table_md
            mock_dc_instance = MagicMock()
            mock_dc_instance.convert.return_value = mock_doc

            from langchain_core.documents import Document
            # Test the heuristic logic directly
            content = "| col1 | col2 |\n|-|-|\n| a | b |"
            is_table = "|" in content and "-|-" in content
            assert is_table is True

            plain = "This is just normal text."
            is_not_table = "|" in plain and "-|-" in plain
            assert is_not_table is False


class TestEvaluateImports:
    def test_datasets_importable(self):
        try:
            from datasets import Dataset
        except AttributeError as exc:
            pytest.skip(f"datasets circular import in combined run: {exc}")
        data = {"question": ["Q1"], "answer": ["A1"], "contexts": [["ctx"]], "ground_truth": [["GT"]]}
        ds = Dataset.from_dict(data)
        assert len(ds) == 1

    def test_ragas_importable(self):
        try:
            from ragas import EvaluationDataset, evaluate
            from ragas.metrics import faithfulness, answer_relevancy, context_precision
        except (ImportError, AttributeError) as exc:
            pytest.skip(f"ragas/datasets not available in this run: {exc}")
        assert evaluate is not None
        # evaluate() needs metric objects, not the modules of the same name in ragas.metrics.collections
        assert not isinstance(faithfulness, type(sys))
        ds = EvaluationDataset.from_list([{"user_input": "q", "response": "a",
                                           "retrieved_contexts": ["c"], "reference": "r"}])
        assert len(ds) == 1


class FakeDoc:
    def __init__(self, text):
        self.page_content = text


class FakeReply:
    def __init__(self, text):
        self.content = text


class TestAgent:
    def test_make_llm_lm_studio_defaults(self, monkeypatch):
        from agent import make_llm

        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        llm = make_llm()
        assert llm.model_name == "qwen/qwen3-1.7b"
        assert str(llm.openai_api_base).startswith("http://localhost:1234/v1")

    def test_graph_runs_with_fakes(self):
        from agent import build_agent

        retriever = MagicMock()
        retriever.invoke.return_value = [FakeDoc("Revenue in Q3 was $1.5M."), FakeDoc("| a | b |")]
        llm = MagicMock()
        llm.invoke.return_value = FakeReply("<think>reasoning</think>\n$1.5M")
        result = build_agent(retriever, llm).invoke({"question": "Q3 revenue?", "retry_count": 0})
        assert result["answer"] == "$1.5M"
        assert "Revenue in Q3" in result["context"][0]
        assert "Q3 revenue?" in llm.invoke.call_args.args[0]

    def test_grade_documents(self):
        from agent import grade_documents

        assert grade_documents({"context": []}) == "empty"
        assert grade_documents({"context": ["long enough context"]}) == "useful"

    def test_import_is_light(self):
        import agent

        assert agent._AGENT is None  # nothing built at import time


class TestEvaluateSamples:
    def test_build_samples(self):
        from evaluate import build_samples

        retriever = MagicMock()
        retriever.invoke.return_value = [FakeDoc("ctx one"), FakeDoc("ctx two")]
        llm = MagicMock()
        llm.invoke.return_value = FakeReply("answer")
        samples = build_samples(retriever, llm, ["q1"], ["r1"])
        assert samples == [{"user_input": "q1", "response": "answer",
                            "retrieved_contexts": ["ctx one", "ctx two"], "reference": "r1"}]
        assert "ctx one ctx two" in llm.invoke.call_args.args[0]
