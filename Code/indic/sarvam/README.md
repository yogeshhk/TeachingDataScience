# Sarvam AI examples

Scripts for [Sarvam AI](https://www.sarvam.ai/) services for Indian languages (speech, translation, transliteration,
text to speech, chat) and Sarvam's open 2B model.

## Files

| File | Description |
|------|-------------|
| `savamai_testing.py` | SDK tour: chat, summary, question answering, translation (`client.text.translate`) |
| `huggingface_apis.py` | Sarvam 2B text completion through transformers; loads only from the local cache unless `--download` |
| `cheatsheet/` | Numbered demos: translation, speech to text (modes and streaming), text to speech, a voice pipeline, transliteration, chat, OCR, call analytics, a LiveKit voice agent |
| `test_sarvam.py` | Offline tests: the SDK client is mocked; every cheatsheet is imported with a fake key |

## Setup

The cloud APIs need a key in the environment, never in a file: `SARVAM_API_KEY` (set it in your shell). The LiveKit
agent also needs the `livekit-agents` packages, which are not in the `genai` environment (its test is skipped).

```bash
conda run -n genai python savamai_testing.py
conda run -n genai python cheatsheet/01_translate_demo.py
conda run -n genai python -m pytest -q
```

## Offline alternative

[`../local/`](../local/) does translation and chat with a model in LM Studio, no key needed.

## Related

- [`../marathi/`](../marathi/): Marathi models through transformers
- `../../nlp/`: general NLP material
