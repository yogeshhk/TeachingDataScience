# Local Indian-language translation and chat

`indic_local.py` translates between English and Indian languages and answers questions in them, entirely on this
machine: no API key, no cloud call.

## Backends

- **LM Studio (default).** Any OpenAI-compatible server: `LLM_BASE_URL` (default `http://localhost:1234/v1`),
  `LLM_API_KEY` (default `lm-studio`), `LLM_MODEL` (default `qwen/qwen3-1.7b`). Load a model that knows Indian
  languages, for example a Gemma 2 instruct model, and set `LLM_MODEL` to the id LM Studio shows. Small general models
  translate into Hindi or Marathi only roughly.
- **Hugging Face cache only.** `cached_pipeline(repo_id)` loads a transformers model with `local_files_only=True` when
  it is already downloaded and returns `None` otherwise. It never downloads.

## Run

```bash
conda run -n genai python indic_local.py translate "Good morning, how are you?" --to mr
conda run -n genai python indic_local.py translate "नमस्कार, तुम्ही कसे आहात?" --source mr --to en
conda run -n genai python indic_local.py chat "भारतातील सर्वात लांब नदी कोणती?"
conda run -n genai python -m pytest -q
```

Language codes: `en hi mr bn gu kn ml od pa ta te ur sa` (a `-IN` suffix, as in the Sarvam API, also works).

```python
from indic_local import LocalIndicLLM

llm = LocalIndicLLM()
print(llm.translate("The meeting is at 10 am.", target="hi"))
```

The tests mock the LLM client and the Hugging Face cache lookup.
