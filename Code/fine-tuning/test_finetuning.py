"""
CPU smoke tests for the fine-tuning folder. No GPU, no network.

- The dataset formatting used by custom_finetuning_trainer.py.
- One LoRA training step on SmolLM2-135M-Instruct, if that model is already in the Hugging Face cache
  (otherwise skipped). It shows the transformers + peft stack in this environment can train on a CPU.
"""
import os

import pandas as pd
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download in a test

from custom_finetuning_trainer import format_dataset, to_llama_instruct  # noqa: E402

SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def test_to_llama_instruct():
    assert to_llama_instruct("Why?", "Because.") == "[INST] Why? [/INST] Because. "


def test_format_dataset_default_path(tmp_path):
    raw = tmp_path / "qa.csv"
    pd.DataFrame({"Context": ["Q1", "Q2"], "Response": ["A1", "A2"]}).to_csv(raw, index=False)
    out = format_dataset(str(raw))
    assert out == str(tmp_path / "qa_formatted.csv")
    df = pd.read_csv(out)
    assert list(df.columns) == ["text"]
    assert df["text"].tolist() == ["[INST] Q1 [/INST] A1 ", "[INST] Q2 [/INST] A2 "]


def test_format_dataset_given_path(tmp_path):
    raw = tmp_path / "qa.csv"
    pd.DataFrame({"Context": ["Q"], "Response": ["A"]}).to_csv(raw, index=False)
    target = tmp_path / "out.csv"
    assert format_dataset(str(raw), str(target)) == str(target)
    assert target.exists()


def _smol_cached():
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(SMOL, "config.json"), str)
    except Exception:
        return False


@pytest.mark.skipif(not _smol_cached(), reason="SmolLM2-135M-Instruct not in the local Hugging Face cache")
def test_one_lora_step_on_cpu():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(SMOL)
    model = AutoModelForCausalLM.from_pretrained(SMOL, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                             task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert 0 < sum(p.numel() for p in trainable) < 1_000_000  # only the LoRA adapters train

    batch = tok([to_llama_instruct("What is 2+2?", "4")], return_tensors="pt")
    batch["labels"] = batch["input_ids"].clone()
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    loss0 = model(**batch).loss
    loss0.backward()
    opt.step()
    opt.zero_grad()
    loss1 = model(**batch).loss
    assert torch.isfinite(loss0) and loss1.item() < loss0.item()
