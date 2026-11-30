# Docling: Book QA and Parsing Examples

A Streamlit app for asking questions about a PDF book (Docling for parsing, LangChain and FAISS for
retrieval, a local LLM server for answers), plus a set of small Docling example scripts and notebooks.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | Streamlit UI: upload a PDF, chat, view source chunks and the Docling markdown |
| `docling_book_loader.py` | Core, no UI: `DoclingBookLoader`, `ConversationalQA` (history-aware retrieval QA, replaces LangChain's retired `ConversationalRetrievalChain`), `BookQASystem`, `make_llm` |
| `AI-Engineer-Skool_booktutor.py` | A command-line book tutor (adapted third-party script) on the same core |
| `docling_examples_*.py` | Small examples: simple and custom conversion, tables and table export, scanned PDFs, LangChain RAG (in-memory store), LlamaIndex RAG (in-memory Chroma) |
| `test_docling_examples.py` | Offline smoke tests: every script imports without converting anything; the QA chain, loaders and table export run on fakes |
| `docling.ipynb`, `mayurji_docling-*.ipynb`, `sudarshan_koirala_docling.ipynb` | Tutorial notebooks |
| `docling-demo-project-bextuychiev/` | A third-party demo project with its own `README.md` and `requirements.txt`, switched to local defaults |
| `data/` | Sample PDFs (including `scanned.pdf` and `table.pdf`) |

Example output (tables as CSV and HTML, JSON, Markdown) goes to `scratch/`, which is git-ignored. Earlier exports are
archived outside the repo.

## Run

```bash
conda run -n genai streamlit run streamlit_app.py
conda run -n genai python docling_examples_tables.py
conda run -n genai python AI-Engineer-Skool_booktutor.py data/sample.pdf
conda run -n genai python -m pytest -q
```

The first conversion downloads Docling's layout and table models; on Windows without Developer Mode set
`HF_HUB_DISABLE_SYMLINKS=1` for that first run.

## LLM settings

Any OpenAI-compatible server, LM Studio by default: `LLM_BASE_URL` (default `http://localhost:1234/v1`),
`LLM_API_KEY` (default `lm-studio`), `LLM_MODEL` (default `qwen/qwen3-1.7b`). Start the server before asking
questions; a connection error means it is not running.

## Configuration

Set in `docling_book_loader.py`:

- Docling pipeline: OCR on, table structure on, automatic accelerator with 8 threads
- Chunking: 1000 characters with 200 overlap (`RecursiveCharacterTextSplitter`)
- Retrieval: FAISS, MMR search, 5 chunks per query; the index is saved beside the PDF as `<pdf>_faiss_index` and reused
- FAISS needs a `faiss` build that matches the installed numpy

## Tips

- The first load of a book is slow; later loads reuse the saved index.
