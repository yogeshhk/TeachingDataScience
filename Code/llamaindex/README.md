# LlamaIndex Examples

Scripts and notebooks covering LlamaIndex fundamentals, RAG patterns, agents, and integrations with local models
(LM Studio, HuggingFace embeddings) and optional cloud providers.

## Setup

The author's shared conda env is `genai`. On a fresh machine:

```bash
conda env create -f environment.yml
conda activate llamaindex
```

## Default models: local, no key
Every script takes its models from `local_models.py`:
- LLM: `OpenAILike` pointed at LM Studio's OpenAI-compatible local server. Load a small model in LM Studio
  (default id `qwen/qwen3-1.7b`) and start the server (Developer tab).
- Embeddings: `HuggingFaceEmbedding` with `BAAI/bge-small-en-v1.5`, downloaded once, then run on the CPU.

| Variable | Default |
|----------|---------|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` (ignored by LM Studio) |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` |

`opensource_settings.py` shows the alternative `LMStudio` client (`LLM_CLIENT=lmstudio`). Cloud services stay
optional and read their keys from the environment: Groq (`GROQ_API_KEY`, see the comment in `local_models.py`),
LlamaParse (`LLAMA_CLOUD_API_KEY`), Tavily (`TAVILY_API_KEY`), Arize Phoenix tracing (`PHOENIX_API_KEY`, needs
`llama-index-callbacks-arize-phoenix`).

## Structure

```
llamaindex/
|-- data/                        # Sample documents for RAG demos (gitignored)
|-- data_query_modules/          # Saved index stores (JSON)
|-- storage/                     # Persisted index storage
|-- pdf/                         # PDF exports of some notebooks
|-- local_models.py              # The one place to choose the models
|-- *.py                         # Standalone scripts (each has main())
|-- test_llamaindex_scripts.py   # Offline tests (with conftest.py)
`-- *.ipynb                      # Tutorial notebooks
```

## Key Files

| File | Description |
|------|-------------|
| `cookbook_llama3_with_groq.py` | Cookbook recipes (completion, RAG, router, text-to-SQL, structured output) and a ReAct agent; the name is historical, the default model is local |
| `llamaindex_cookbook_ollama_mistral_llamaindex.ipynb` | Local RAG using Ollama + Mistral (needs `llama-index-llms-ollama`) |
| `docs_llamaindex_building_agent.py` | `FunctionAgent` with two math tools |
| `docs_llamaindex_prompts.py`, `docs_llamaindex_using_llms.py` | Prompt templates; complete, stream, chat and tool calls |
| `docx_llamaindex_text2sql_quide.py` | Text-to-SQL guide (the filename spells "quide") |
| `llamaindex_deep_research_agent.py` | Stateful `AgentWorkflow`: a tool writes into the workflow state (`ctx.store`) |
| `opensource_settings.py`, `opensource_example.py` | Open-source model settings and a RAG run that uses them |
| `Workflows_walkthrough.ipynb` | LlamaIndex Workflows API walkthrough |
| `llamaindex_runllama_1_llms.ipynb` to `llamaindex_runllama_5_retrieval.ipynb` | Series: LLMs, documents and nodes, evaluation baseline, embeddings, retrieval |
| `tylerprogramming - 01 ...` onwards | Short scripts (get running, chat engine, chatbot, RAG pipeline, observability, basic agent, LlamaParse), with their own `tylerprogramming - README.md` |

## Tests
Offline (mock LLM and mock embeddings, the network is blocked in `conftest.py`):
```bash
conda run -n genai python -m pytest -q
```

## Note on API versions
The scripts use LlamaIndex 0.14 (`llama_index.core`, `Settings`, workflow agents: `ReActAgent(...)` and
`await agent.run(...)`). In the notebooks, legacy imports (`from llama_index import ...`, `ServiceContext`) were
moved to `llama_index.core` and `Settings` where the change is mechanical. Still on older APIs: the
`run-llama-*` workshop notebooks (`OpenAIAgent`, `FunctionCallingAgentWorker`, and Qdrant, Anthropic, Cohere and
Mistral integrations that are not installed), `llamaIndex_opensource_llms.ipynb` (`LLMPredictor`, GPT4All era)
and the graph-drawing cells of `Workflows_walkthrough.ipynb` (need `llama-index-utils-workflow`).
