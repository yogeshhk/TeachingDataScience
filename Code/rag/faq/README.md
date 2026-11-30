# FAQ Chatbot with RAG

A FAQ chatbot built with LlamaIndex. It embeds the questions from a CSV of question-answer pairs, finds the most
similar question for a user query, and returns its stored answer if the cosine similarity is above a threshold. Answers
come straight from the CSV, so no LLM call and no API key are needed to chat.

## Files

| File | Purpose |
|---|---|
| `main_faq_chatbot.py` | `FAQChatbot` class (index the questions, `query()`, `get_faq_stats()`); running it tests a few questions on `data/BankFAQs.csv` |
| `streamlit_main.py` | Streamlit UI: upload a CSV in the sidebar, chat, adjust the similarity threshold (uploads get an in-memory index) |
| `benchmark_testing.py` | Benchmarks random questions from the CSV by cosine similarity (default) or an LLM judge |
| `test_chatbot_faqs.py` | Offline pytest suite with a toy embedding (no downloads, no API calls) |
| `data/BankFAQs.csv` | Sample FAQ data (columns `Question`, `Answer`, `Class`) |
| `environment.yml`, `requirements.txt` | Dependencies (conda environment `chatbot-faqs`) |
| `storage/` | Saved FAISS index of `data/BankFAQs.csv`; `benchmark_results.csv` is benchmark output |

## Run

```bash
conda run -n genai streamlit run streamlit_main.py
conda run -n genai python main_faq_chatbot.py
conda run -n genai python benchmark_testing.py
conda run -n genai python -m pytest -q
```

## CSV format

The first column holds the questions and the second the answers; further columns are ignored and
empty rows are dropped.

## Configuration

- Similarity threshold (cosine): the constructor default is 0.7; the Streamlit slider runs from 0.1 to 1.0
  (default 0.7) and `main_faq_chatbot.py` tests with 0.6. Lower is looser matching, higher is stricter. FAISS
  `IndexFlatL2` returns squared L2 distances; the chatbot converts them to cosine before the comparison.
- Vector store: FAISS in `storage/` when `faiss` imports cleanly, otherwise an in-memory index
  (`FAQChatbot(..., use_faiss=False)` forces in-memory).
- LLM (only the benchmark's `'llm'` judge mode uses it): any OpenAI-compatible server, LM Studio by default
  (`LLM_BASE_URL` default `http://localhost:1234/v1`, `LLM_API_KEY` default `lm-studio`, `LLM_MODEL` default
  `qwen/qwen3-1.7b`). Without a reachable server the judge falls back to word overlap.
- Benchmark mode: `evaluation_mode='cosine'` (sentence-transformers embeddings) or `'llm'`, set where
  `BenchmarkTester` is constructed.
