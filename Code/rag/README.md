# Retrieval-Augmented Generation (RAG)

Five RAG projects, ordered as a learning ladder: each step adds one idea to the one before. Document parsing on its
own (turning PDFs into text, tables and structure) is in [`../doc-parsing/`](../doc-parsing/).

| Step | Folder | What it adds | Tests |
|---|---|---|---|
| Match a question to stored answers | [`faq/`](faq/) | Embeddings and nearest-neighbour search over FAQ pairs (LlamaIndex, Hugging Face); a Streamlit page over a core module | 16 |
| Mixed documents | [`multimodal/`](multimodal/) | Docling splits text, tables, images and code; only short descriptions are embedded; a shared text-to-SQL table agent; LangChain, LlamaIndex and RAGAS variants | 31 |
| Structure-aware | [`omni/`](omni/) | Markdown-first ingestion that keeps tables and headers; a LangGraph agent and an evaluation script | 14 |
| Knowledge graphs | [`graph/`](graph/) | A graph instead of a vector index (NetworkX, `GraphQAChain`); [`graph/dbpedia/`](graph/dbpedia/) adds SPARQL on DBpedia and predicate clustering | 11 |
| An end-to-end app | [`resume/`](resume/) | Parse resumes (Docling plus an LLM to JSON), then chat with them through a vector index | 21 |

## LLM

Every project uses an OpenAI-compatible server, by default LM Studio on this machine. Set `LLM_BASE_URL` (default
`http://localhost:1234/v1`), `LLM_API_KEY` (default `lm-studio`) and `LLM_MODEL` (default `qwen/qwen3-1.7b`) to use
another one; a cloud provider is optional and needs a current model id from its own list. No project ships a default
cloud model id, because providers retire them.

Run any project's tests from its folder: `conda run -n genai python -m pytest -q`. The tests mock every model call.
Each folder keeps its own README, `environment.yml` and data.

`resume/data/` holds only fictitious samples; real resumes are personal data and are git-ignored there.
