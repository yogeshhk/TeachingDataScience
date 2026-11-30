# Resume parsing and RAG

Parse resumes into JSON and chat with a folder of resumes through a small RAG pipeline. Everything runs locally by
default: the LLM is any OpenAI-compatible server, LM Studio on this machine unless you say otherwise.

## LLM settings

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` | OpenAI-compatible endpoint (LM Studio) |
| `LLM_API_KEY` | `lm-studio` | Key for that endpoint |
| `LLM_MODEL` | `qwen/qwen3-1.7b` | Model id loaded in LM Studio |

A cloud server works the same way (for Groq: `LLM_BASE_URL=https://api.groq.com/openai/v1`, your key and a model id
from the provider's current model list). The native Groq parser has no default model, because Groq retires ids often:
set `GROQ_API_KEY` and `GROQ_MODEL`.

## Files

- `llm_parsing.py`: `ResumeParser`, resume text to JSON through the configured LLM (tolerant JSON extraction).
- `llm_parsing_groq.py`: `GroqResumeParser`, optional cloud variant on the Groq SDK with JSON mode.
- `llm_parsing_docling.py`: `DoclingResumeParser`, Docling converts the file to Markdown locally, then the LLM parses it.
- `llm_llamaindex_rag.py`: `ResumeRAG`, semantic chunking, a vector index (FAISS when it imports, else in-memory) and
  the configured LLM.
- `streamlit_main.py`: upload resumes and chat with them.
- `docling_demo.py`: convert a PDF to Markdown (`python docling_demo.py [pdf-or-url]`).
- `data/`: only fictitious samples (`sample_resume.pdf`, `resume1.txt`, `resume2.txt`). Never add a real person's
  resume; the tests check that nothing else is there.

## Run

```bash
conda run -n genai python llm_parsing.py              # parse a built-in fictitious resume
conda run -n genai python llm_parsing_docling.py      # Docling plus LLM on data/sample_resume.pdf
conda run -n genai python llm_llamaindex_rag.py       # RAG over data/
conda run -n genai streamlit run streamlit_main.py
conda run -n genai python -m pytest -q                # offline tests, every LLM mocked
```

The first Docling run downloads its layout models into the Hugging Face cache. On Windows without Developer Mode set
`HF_HUB_DISABLE_SYMLINKS=1` before that first run.

## Disclaimer

A demonstration project. Make sure you have the right to process any resume you upload, and keep API keys in
environment variables, never in source files.
