# Marathi with Hugging Face models

| File | Model | What it does |
|---|---|---|
| `huggingface_sample.py` | [MahaMarathi 7B base](https://huggingface.co/marathi-llm/MahaMarathi-7B-v24.01-Base) | Continues a Marathi prompt |
| `huggingface_aya.py` | [Aya 101](https://huggingface.co/CohereForAI/aya-101) | Marathi to English translation and a Hindi question |
| `test_marathi.py` | | Offline tests: every model load is mocked |

Both scripts use the current transformers API (`AutoTokenizer`, `AutoModelFor...`, `dtype`, `max_new_tokens`) and load
only from the local Hugging Face cache unless you pass `--download`. The models are large (about 14 GB and tens of GB),
so for a quick offline run use [`../local/`](../local/) with a model in LM Studio. On Windows without Developer Mode
set `HF_HUB_DISABLE_SYMLINKS=1` before a download.

```bash
conda run -n genai python huggingface_sample.py --download "मराठी भाषा"
conda run -n genai python -m pytest -q
```

Dataset for fine-tuning experiments: [Telugu-LLM-Labs Marathi Alpaca (cleaned, filtered)](https://huggingface.co/datasets/Telugu-LLM-Labs/marathi_alpaca_yahma_cleaned_filtered/tree/main/data).
