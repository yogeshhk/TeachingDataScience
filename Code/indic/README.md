# Indian languages

AI for Indian languages: speech, translation, text to speech, and Marathi text generation.

| Folder | Covers | Runs on | Tests |
|---|---|---|---|
| [`local/`](local/) | Translation and chat in Indian languages with a local model; a cache-only transformers loader | LM Studio on this machine (no key); Hugging Face cache, never downloads | 13 |
| [`sarvam/`](sarvam/) | Sarvam AI services (speech to text, translation, transliteration, text to speech, chat, OCR, call analytics, a LiveKit voice agent) in a numbered `cheatsheet/`, plus Sarvam's open 2B model | Cloud APIs: needs `SARVAM_API_KEY` in the environment; the 2B model runs locally once downloaded | 15, LiveKit skipped |
| [`marathi/`](marathi/) | Marathi text generation and translation with Hugging Face models (MahaMarathi, Aya) | Hugging Face `transformers`, cache first | 5 |

Run all tests from this folder: `conda run -n genai python -m pytest -q` (offline: every client and model load is
mocked).

Related material elsewhere:
- [`../nlp/spacy/`](../nlp/spacy/): Hindi and Marathi NER training configs (AI4Bharat Naamapadam data).
- The FrugalAI repo: `code/inglish` (technical English to Hindi and Marathi translation that keeps the technical
  terms, plus podcasts) and `code/dhir-server` (running the Indian model Dhir 2B on a CPU).

Keys are environment variables only, never a file in this public repo.
