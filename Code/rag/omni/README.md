# Omni-RAG: Multimodal Retrieval Augmented Generation

A RAG system that keeps document structure (tables, headers) by working in Markdown first.

## Features

- **Docling:** parses PDFs to Markdown and keeps table layout for the LLM (`backend.py`, `OmniIngestor`).
- **LangGraph agent:** a retrieve then generate graph (`agent.py`, `build_agent`, `get_rag_agent`). Nothing heavy runs
  at import time.
- **Local LLM by default:** any OpenAI-compatible server, LM Studio unless you set otherwise.
- **Ragas evaluation:** faithfulness, answer relevancy and context precision (`evaluate.py`).

## LLM settings

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` (LM Studio) |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

For a cloud server set all three to that provider's endpoint, key and a current model id. Keys only in environment
variables.

## Run

```bash
conda run -n genai streamlit run app.py          # upload a PDF, then ask questions
conda run -n genai python agent.py "your question"
conda run -n genai python evaluate.py            # after ingesting a document
conda run -n genai python -m pytest -q           # offline tests, LLM and stores mocked
```

The Chroma store is written to `./chroma_db` beside the scripts. A small local model is a weak Ragas judge; use a
larger model for meaningful scores.
