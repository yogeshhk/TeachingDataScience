"""
Tests for Pydantic chunk models and DoclingParser utilities in docling_parsing.py.
Runs without API keys or model downloads.
"""
import sys
import os
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

@pytest.fixture
def mock_heavy_imports():
    """Patch heavy model loading so tests run without downloading anything."""
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("transformers.AutoProcessor.from_pretrained", return_value=MagicMock()), \
         patch("transformers.AutoModelForVision2Seq.from_pretrained", return_value=MagicMock()), \
         patch("docling.document_converter.DocumentConverter", return_value=MagicMock()):
        yield


from docling_parsing import (
    ChunkType, BaseChunk, TextChunk, TableChunk, ImageChunk, CodeChunk, DoclingParser
)


class TestChunkTypeEnum:
    def test_text_value(self):
        assert ChunkType.TEXT.value == "text"

    def test_table_value(self):
        assert ChunkType.TABLE.value == "table"

    def test_image_value(self):
        assert ChunkType.IMAGE.value == "image"

    def test_code_value(self):
        assert ChunkType.CODE.value == "code"


class TestTextChunk:
    def test_basic_creation(self):
        chunk = TextChunk(chunk_id="t1", chunk_type=ChunkType.TEXT, text_content="Hello world")
        assert chunk.text_content == "Hello world"
        assert chunk.chunk_type == ChunkType.TEXT

    def test_default_word_count_is_none(self):
        chunk = TextChunk(chunk_id="t2", chunk_type=ChunkType.TEXT, text_content="Hi")
        assert chunk.word_count is None

    def test_with_parent_heading(self):
        chunk = TextChunk(chunk_id="t3", chunk_type=ChunkType.TEXT, text_content="Body",
                          parent_heading="Section 1")
        assert chunk.parent_heading == "Section 1"

    def test_parent_heading_none_safe_join(self):
        """Verifies the null-safe heading concat pattern used in the codebase."""
        chunk = TextChunk(chunk_id="t4", chunk_type=ChunkType.TEXT, text_content="Body")
        heading = chunk.parent_heading or ""
        result = f"{heading} : {chunk.description}" if heading else chunk.description
        assert result == ""

    def test_parent_heading_with_description(self):
        chunk = TextChunk(chunk_id="t5", chunk_type=ChunkType.TEXT, text_content="Body",
                          parent_heading="Intro", description="A summary")
        heading = chunk.parent_heading or ""
        result = f"{heading} : {chunk.description}" if heading else chunk.description
        assert result == "Intro : A summary"


class TestTableChunk:
    def test_basic_creation(self):
        chunk = TableChunk(
            chunk_id="tbl1", chunk_type=ChunkType.TABLE,
            table_data=[["A", "B"], ["1", "2"]], headers=["col1", "col2"]
        )
        assert chunk.headers == ["col1", "col2"]
        assert len(chunk.table_data) == 2

    def test_optional_fields_default_none(self):
        chunk = TableChunk(
            chunk_id="tbl2", chunk_type=ChunkType.TABLE,
            table_data=[], headers=[]
        )
        assert chunk.table_html is None
        assert chunk.num_rows is None
        assert chunk.num_cols is None


class TestImageChunk:
    def test_all_defaults_none(self):
        chunk = ImageChunk(chunk_id="img1", chunk_type=ChunkType.IMAGE)
        assert chunk.image_path is None
        assert chunk.image_base64 is None
        assert chunk.image_format is None
        assert chunk.width is None
        assert chunk.height is None

    def test_with_path(self):
        chunk = ImageChunk(chunk_id="img2", chunk_type=ChunkType.IMAGE,
                           image_path="/tmp/fig1.png", image_format="png")
        assert chunk.image_path == "/tmp/fig1.png"
        assert chunk.image_format == "png"


class TestCodeChunk:
    def test_basic_creation(self):
        chunk = CodeChunk(chunk_id="c1", chunk_type=ChunkType.CODE,
                          code_content="print('hello')")
        assert chunk.code_content == "print('hello')"
        assert chunk.programming_language is None

    def test_with_language(self):
        chunk = CodeChunk(chunk_id="c2", chunk_type=ChunkType.CODE,
                          code_content="x = 1", programming_language="python",
                          line_count=1)
        assert chunk.programming_language == "python"
        assert chunk.line_count == 1


class TestDoclingParserDevice:
    def test_auto_device_returns_string(self):
        with patch("docling.document_converter.DocumentConverter"), \
             patch("transformers.AutoTokenizer.from_pretrained"), \
             patch("transformers.AutoProcessor.from_pretrained"), \
             patch("transformers.AutoModelForVision2Seq.from_pretrained"):
            parser = DoclingParser.__new__(DoclingParser)
            result = DoclingParser._get_device(parser, "auto")
            assert result in ("cuda", "cpu")

    def test_explicit_cpu(self):
        parser = DoclingParser.__new__(DoclingParser)
        assert DoclingParser._get_device(parser, "cpu") == "cpu"

    def test_explicit_cuda(self):
        parser = DoclingParser.__new__(DoclingParser)
        assert DoclingParser._get_device(parser, "cuda") == "cuda"

    def test_init_uses_lm_studio_chat_model(self, monkeypatch):
        """Parser init builds a chat model on the local OpenAI-compatible server, no key needed."""
        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        with patch("docling_parsing.DocumentConverter"), \
             patch("transformers.AutoProcessor.from_pretrained"), \
             patch("transformers.AutoModelForVision2Seq.from_pretrained"):
            parser = DoclingParser(device="cpu")
        assert parser.text_model.model_name == "qwen/qwen3-1.7b"
        assert str(parser.text_model.openai_api_base).startswith("http://localhost:1234/v1")

    def test_use_llm_false_gives_fallback_descriptions(self):
        with patch("docling_parsing.DocumentConverter"), \
             patch("transformers.AutoProcessor.from_pretrained"), \
             patch("transformers.AutoModelForVision2Seq.from_pretrained"):
            parser = DoclingParser(device="cpu", use_llm=False)
        assert parser.text_model is None
        assert parser._generate_text_description("First sentence. Second one. Third.").startswith("First sentence")

    def test_text_description_strips_think(self):
        parser = DoclingParser.__new__(DoclingParser)
        parser.text_model = MagicMock()
        parser.text_model.invoke.return_value = MagicMock(content="<think>x</think> A short summary.")
        assert parser._generate_text_description("Some text.") == "A short summary."


class TestLlmConfig:
    def test_defaults(self, monkeypatch):
        from llm_config import llm_settings

        for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            monkeypatch.delenv(var, raising=False)
        assert llm_settings() == ("http://localhost:1234/v1", "lm-studio", "qwen/qwen3-1.7b")

    def test_llamaindex_llm(self, monkeypatch):
        from llm_config import make_llamaindex_llm

        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        monkeypatch.setenv("LLM_MODEL", "m2")
        llm = make_llamaindex_llm()
        assert llm.model == "m2"
        assert llm.api_base == "http://localhost:1234/v1"

    def test_clean_reply(self):
        from llm_config import clean_reply

        assert clean_reply("<think>a\nb</think>\n answer ") == "answer"
        assert clean_reply(None) == ""


TABLE = TableChunk(chunk_id="t", chunk_type=ChunkType.TABLE, headers=["year", "revenue"],
                   table_data=[["2022", "10"], ["2023", "15"]], num_rows=2, num_cols=2)


class TestTableAgent:
    def test_clean_sql_variants(self):
        from table_agent import FALLBACK_SQL, clean_sql

        assert clean_sql("```sql\nSELECT year FROM query_table\n```") == "SELECT year FROM query_table;"
        assert clean_sql("<think>hm</think>SELECT 1; DROP TABLE x;") == "SELECT 1;"
        assert clean_sql("no sql here") == FALLBACK_SQL
        assert clean_sql("SELECT * FROM t WHERE 1; DELETE FROM t") == "SELECT * FROM t WHERE 1;"

    def test_query_with_fake_llm(self):
        from table_agent import TableQueryAgent

        agent = TableQueryAgent(generate=lambda p: "SELECT revenue FROM query_table WHERE year = '2023'")
        result = agent.query_table(TABLE, "Revenue in 2023?")
        assert "15" in result and "10" not in result.split("\n", 2)[2]
        assert agent.temp_db_path is None  # temp file cleaned up

    def test_fallback_without_llm(self):
        from table_agent import TableQueryAgent

        result = TableQueryAgent().query_table(TABLE, "anything")
        assert "2 rows" in result


class TestLlamaIndexPipelineOffline:
    def test_ingest_and_query_with_mocks(self):
        from llama_index.core.embeddings import MockEmbedding
        from llama_index.core.llms import MockLLM

        import llamaindex_rag

        with patch.object(llamaindex_rag, "HuggingFaceEmbedding", return_value=MockEmbedding(embed_dim=8)):
            rag = llamaindex_rag.MultiModalRAG(device="cpu", llm=MockLLM())
        text = TextChunk(chunk_id="x", chunk_type=ChunkType.TEXT, text_content="Revenue grew.",
                         description="revenue text")
        table = TABLE.model_copy(update={"description": "revenue table"})
        rag.ingest_chunks([text, table])
        assert rag.get_statistics()["total_chunks"] == 2
        assert isinstance(rag.query("What was the revenue?"), str)


class TestRagasHelpers:
    def test_build_samples(self):
        import pandas as pd
        from ragas_rag import build_samples

        df = pd.DataFrame({"Question": ["q1"], "Answer": ["a1"]})
        samples = build_samples(df, lambda q: ("resp", ["ctx"]))
        assert samples == [{"user_input": "q1", "response": "resp", "retrieved_contexts": ["ctx"],
                            "reference": "a1"}]

    def test_benchmark_file_exists(self):
        from ragas_rag import BENCHMARK_FILE

        assert BENCHMARK_FILE.exists()


class TestLangchainRagImports:
    def test_module_imports_and_prompt(self):
        import langchain_rag

        assert langchain_rag.ChatPromptTemplate.__module__.startswith("langchain_core")
