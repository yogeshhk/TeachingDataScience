# OrgPedia: question-answer pairs from a document

One small example: read a document, split it into chunks, and ask a local LLM for question-answer pairs grounded in
each chunk. The pairs can seed an FAQ, a quiz, or the evaluation set of a RAG system (see `../rag/`). The project grew
out of OrgPedia, which organises Indian government orders.

## Files

| File | Purpose |
|---|---|
| `qa_generator.py` | Core class `QAPairGenerator` (no UI) plus helpers `load_text`, `chunk_text`, `parse_pairs`, and a small command line |
| `test_qa_generator.py` | Offline tests: the LLM client is mocked, the sample PDF is read locally |
| `data/202306051714265729.pdf` | Sample input: a short public Maharashtra Home Department order in Marathi (two pages, with a text layer), published on maharashtra.gov.in under that reference code |

## LLM settings

Any OpenAI-compatible server, LM Studio by default:

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

The prompt asks for pairs in the language of the text. A small model handles English well but Marathi only roughly;
load a stronger multilingual model in LM Studio and set `LLM_MODEL` for better Marathi pairs.

## Run

```bash
conda run -n genai python qa_generator.py                         # the sample order, 3 pairs per chunk
conda run -n genai python qa_generator.py my.pdf -n 5 -o pairs.json
conda run -n genai python -m pytest -q
```

```python
from qa_generator import QAPairGenerator

pairs = QAPairGenerator().generate_from_file("data/202306051714265729.pdf", n_per_chunk=3)
```

Each pair is `{"question", "answer", "chunk"}`. PDFs are read through their text layer (`pypdf`); a scanned PDF needs
OCR first (see `../doc-parsing/`). Check generated pairs by hand before using them as ground truth.

## History

The earlier experiments (LlamaIndex sub-question engine, `lmqg`, a Hugging Face Inference API question generator,
legacy LlamaIndex dataset generation) and the remaining order PDFs and spreadsheet were archived outside the repo
when this example replaced them.
