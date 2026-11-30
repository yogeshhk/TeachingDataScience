# Fine-Tuning Small Language Models (SLMs)

Notebooks and scripts for fine-tuning small language models (Gemma, Llama, Mistral, Phi, SmolLM) with LoRA, SFT, DPO and Unsloth, plus RAG-versus-fine-tuning notebooks.

```bash
conda env create -f environment.yml
```

Fine-tuning needs a GPU for anything beyond small models; `check_cuda.py` checks that CUDA is visible. When resources are short, a RAG workflow on a base model is often enough before fine-tuning is considered. Working notes are in `Notes.md`.

`Manim-Coder-FineTuning-Experiment.ipynb` (moved from `agents/`) fine-tunes a model to write Manim animation code.

`custom_finetuning_trainer.py` holds `FineTuningTrainer` (QLoRA on a GPU) and `format_dataset`, which turns a CSV with
`Context` and `Response` columns into the LLaMA instruction format.

Tests (CPU, offline): `conda run -n genai python -m pytest test_finetuning.py -q`. They check the formatting and run one
LoRA training step on SmolLM2-135M-Instruct when that model is already in the Hugging Face cache (skipped otherwise).
