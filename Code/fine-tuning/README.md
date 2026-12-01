# Fine-Tuning Small Language Models (SLMs)

Notebooks and scripts for fine-tuning small language models (Gemma, Llama, Mistral, Phi, SmolLM) with LoRA, SFT, DPO and Unsloth, plus RAG-versus-fine-tuning notebooks.

```bash
conda env create -f environment.yml
```

Fine-tuning needs a GPU for anything beyond small models; `check_cuda.py` checks that CUDA is visible. When resources are short, a RAG workflow on a base model is often enough before fine-tuning is considered. Working notes are in `Notes.md`.

`Manim-Coder-FineTuning-Experiment.ipynb` (moved from `agents/`) fine-tunes a model to write Manim animation code.

Colab notebooks (copies; the originals stay in the author's Google Drive so Colab can open them):
`Fine_tune_CodeT5_for_midcurve_generation.ipynb`, `Nemotron3_Midcurve_Finetuning.ipynb` and
`midcurve_finetuning_llm_ludiwg.ipynb` (midcurve generation, data in `data/midcurve_llm*.csv`),
`qna_gst_faqs_ludwig.ipynb` (GST FAQ question answering with Ludwig), `Claude3 Prompt Generated Animation with Manim.ipynb`,
and `Fine-tune CodeT5 for generating docstrings from Ruby code.ipynb` (a tutorial notebook kept for comparison).

`custom_finetuning_trainer.py` holds `FineTuningTrainer` (QLoRA on a GPU) and `format_dataset`, which turns a CSV with
`Context` and `Response` columns into the LLaMA instruction format.

Tests (CPU, offline): `conda run -n genai python -m pytest test_finetuning.py -q`. They check the formatting and run one
LoRA training step on SmolLM2-135M-Instruct when that model is already in the Hugging Face cache (skipped otherwise).
