# Multi-Modal RAG with Docling

A RAG system for documents that mix text, tables, images and code blocks. Docling parses the document
into typed chunks, each chunk gets a short description, and only the descriptions are embedded for
retrieval. Table questions are answered by converting the query to SQL; the other chunk types are
returned as text or description.

## Files

| File | Purpose |
|---|---|
| `docling_parsing.py` | `DoclingParser`: parse a document into Pydantic `TextChunk`, `TableChunk`, `ImageChunk`, `CodeChunk` objects and generate a description for each |
| `llm_config.py` | LLM settings for the folder: LM Studio defaults, LangChain and LlamaIndex model factories, `<think>` cleanup |
| `table_agent.py` | `TableQueryAgent`: text-to-SQL over one table chunk in a temporary SQLite file, read-only guard on the SQL |
| `llamaindex_rag.py` | `MultiModalRAG` and `RAGPipeline` (`process_document`, `query_document`) on LlamaIndex |
| `langchain_rag.py` | The same idea on LangChain with a FAISS index (cached in `data/faiss_index`, chunks in `data/chunks.json`) |
| `ragas_rag.py` | Evaluates the LangChain RAG against `data/testsuite.csv` with Ragas |
| `test_models.py` | Offline pytest suite: every LLM, embedding and converter mocked |
| `data/` | `SampleReport.pdf`, `testsuite.csv`, and the cached `chunks.json` and `faiss_index` |

## LLM settings

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` (LM Studio) |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

Start LM Studio's server with a model loaded. For a cloud server set all three to that provider's endpoint, key and
a current model id. If the server is not reachable, descriptions and answers fall back to simple extractive text.

## Run

```bash
conda run -n genai python llamaindex_rag.py
conda run -n genai python langchain_rag.py
conda run -n genai python ragas_rag.py
conda run -n genai python -m pytest -q
```

```python
from llamaindex_rag import RAGPipeline

pipeline = RAGPipeline()
pipeline.process_document("data/SampleReport.pdf")
print(pipeline.query_document("What are the main topics discussed?"))
```

## Configuration

- Text descriptions: `DoclingParser(text_model_name=None, use_llm=True)` uses `LLM_MODEL`; `use_llm=False` skips the LLM.
- Image descriptions: `microsoft/git-base`; `device` is `"auto"`, `"cpu"` or `"cuda"`.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`.
- `langchain_rag.py` needs a working `faiss` import (a build that matches the installed numpy).
- Delete `data/chunks.json` and `data/faiss_index` to force re-parsing of a changed document.
- A small local model is a weak Ragas judge; use a larger model for meaningful scores.
