"""
Tests for the resume parsers (local LM Studio default, optional Groq, Docling plus LLM) and the RAG wiring.
Offline: every LLM client, converter and embedding model is mocked.
"""
import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import llm_parsing  # noqa: E402
from llm_parsing import ResumeParser, extract_json, llm_settings  # noqa: E402
from llm_parsing_groq import GroqResumeParser  # noqa: E402


def reply(text):
    response = MagicMock()
    response.choices[0].message.content = text
    return response


class TestSettings:
    def test_lm_studio_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            assert llm_settings() == ("http://localhost:1234/v1", "lm-studio", "qwen/qwen3-1.7b")

    def test_env_overrides(self):
        env = {"LLM_BASE_URL": "http://x/v1", "LLM_API_KEY": "k", "LLM_MODEL": "m"}
        with patch.dict(os.environ, env, clear=True):
            assert llm_settings() == ("http://x/v1", "k", "m")

    def test_default_client_points_at_lm_studio(self):
        with patch.dict(os.environ, {}, clear=True), patch("openai.OpenAI") as cls:
            parser = ResumeParser()
        cls.assert_called_once_with(base_url="http://localhost:1234/v1", api_key="lm-studio")
        assert parser.model == "qwen/qwen3-1.7b"


class TestExtractJson:
    def test_plain(self):
        assert extract_json('{"a": 1}') == {"a": 1}

    def test_think_block_and_fence(self):
        assert extract_json('<think>hmm</think>\n```json\n{"name": "X"}\n```') == {"name": "X"}

    def test_garbage(self):
        assert extract_json("no json here") is None
        assert extract_json(None) is None


class TestResumeParser:
    def test_returns_dict(self):
        client = MagicMock()
        client.chat.completions.create.return_value = reply(json.dumps({"name": "Jane Smith"}))
        assert ResumeParser(client=client, model="m").parse_resume_text("Jane Smith") == {"name": "Jane Smith"}

    def test_no_json_mode_for_local(self):
        client = MagicMock()
        client.chat.completions.create.return_value = reply("{}")
        ResumeParser(client=client, model="m").parse_resume_text("x")
        assert "response_format" not in client.chat.completions.create.call_args.kwargs

    def test_prompt_contains_resume_text(self):
        client = MagicMock()
        client.chat.completions.create.return_value = reply("{}")
        ResumeParser(client=client, model="m").parse_resume_text("John Doe, Software Engineer")
        assert "John Doe" in str(client.chat.completions.create.call_args)

    def test_returns_none_on_error(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("down")
        assert ResumeParser(client=client, model="m").parse_resume_text("x") is None


class TestGroqResumeParser:
    def test_raises_on_empty_api_key(self):
        with pytest.raises(ValueError, match="API key cannot be empty"):
            GroqResumeParser(api_key="")

    def test_raises_on_none_api_key(self):
        with pytest.raises((ValueError, TypeError)):
            GroqResumeParser(api_key=None)

    def test_model_required(self):
        with patch.dict(os.environ, {}, clear=True), patch("llm_parsing_groq.Groq"):
            with pytest.raises(ValueError, match="GROQ_MODEL"):
                GroqResumeParser(api_key="fake-key")

    def test_model_from_env(self):
        with patch.dict(os.environ, {"GROQ_MODEL": "some-model"}, clear=True), patch("llm_parsing_groq.Groq"):
            assert GroqResumeParser(api_key="fake-key").model == "some-model"

    def test_custom_model_and_client(self):
        with patch("llm_parsing_groq.Groq") as cls:
            parser = GroqResumeParser(api_key="test-key", model="m")
        cls.assert_called_once_with(api_key="test-key")
        assert parser.model == "m"

    def test_json_mode_requested(self):
        with patch("llm_parsing_groq.Groq") as cls:
            parser = GroqResumeParser(api_key="k", model="m")
        cls.return_value.chat.completions.create.return_value = reply('{"name": "T"}')
        assert parser.parse_resume_text("resume") == {"name": "T"}
        kwargs = cls.return_value.chat.completions.create.call_args.kwargs
        assert kwargs["response_format"] == {"type": "json_object"}


class TestDoclingResumeParser:
    def test_pipeline_with_mocks(self):
        from llm_parsing_docling import DEFAULT, DoclingResumeParser

        converter = MagicMock()
        converter.convert.return_value.document.export_to_markdown.return_value = "# Jane"
        llm = MagicMock()
        llm.parse_resume_text.return_value = {"name": "Jane"}
        assert DoclingResumeParser(llm_parser=llm, converter=converter).parse_resume(DEFAULT) == {"name": "Jane"}
        llm.parse_resume_text.assert_called_once_with("# Jane")

    def test_missing_file(self):
        from llm_parsing_docling import DoclingResumeParser

        with pytest.raises(FileNotFoundError):
            DoclingResumeParser(llm_parser=MagicMock(), converter=MagicMock()).parse_resume("nope.pdf")


class TestRagWiring:
    def test_make_llm_uses_env(self):
        from llm_llamaindex_rag import make_llm

        with patch.dict(os.environ, {"LLM_MODEL": "m1"}, clear=False):
            llm = make_llm()
        assert llm.model == "m1"
        assert llm.api_base == os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1")

    def test_missing_data_dir(self, tmp_path):
        from llama_index.core.embeddings import MockEmbedding
        from llama_index.core.llms import MockLLM
        from llm_llamaindex_rag import ResumeRAG

        rag = ResumeRAG(data_dir=str(tmp_path / "none"), llm=MockLLM(), embed_model=MockEmbedding(embed_dim=8))
        assert rag.index is None
        assert "not been built" in rag.query("q")


class TestDataFolder:
    def test_only_fictitious_samples(self):
        """Personal-data rule: data/ holds only the three fictitious samples."""
        names = set(os.listdir(os.path.join(HERE, "data")))
        assert names <= {"sample_resume.pdf", "resume1.txt", "resume2.txt"}
