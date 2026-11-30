"""Offline tests for the Marathi transformers scripts: every model load is mocked, nothing is downloaded."""
import importlib
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports_are_light():
    """Importing must not load a model."""
    with patch("transformers.AutoModelForCausalLM.from_pretrained") as causal, \
         patch("transformers.AutoModelForSeq2SeqLM.from_pretrained") as seq2seq:
        importlib.import_module("huggingface_sample")
        importlib.import_module("huggingface_aya")
    causal.assert_not_called()
    seq2seq.assert_not_called()


def test_sample_loads_with_current_api():
    import huggingface_sample as hs

    with patch("transformers.AutoTokenizer.from_pretrained") as tok, \
         patch("transformers.AutoModelForCausalLM.from_pretrained") as model:
        hs.load_model()
    assert tok.call_args.kwargs == {"local_files_only": True}
    kwargs = model.call_args.kwargs
    assert "dtype" in kwargs and "torch_dtype" not in kwargs
    assert kwargs["local_files_only"] is True


def test_sample_generate_uses_max_new_tokens():
    import huggingface_sample as hs

    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}
    tokenizer.batch_decode.return_value = ["out"]
    model = MagicMock()
    assert hs.generate(tokenizer, model, "prompt", max_new_tokens=5) == "out"
    assert model.generate.call_args.kwargs["max_new_tokens"] == 5


def test_main_without_cache_is_friendly(capsys):
    import huggingface_aya as ha
    import huggingface_sample as hs

    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("not cached")):
        assert hs.main([]) is None
        assert ha.main([]) is None
    out = capsys.readouterr().out
    assert "not in the local cache" in out


def test_aya_generate_skips_special_tokens():
    import huggingface_aya as ha

    tokenizer = MagicMock()
    tokenizer.decode.return_value = "text"
    model = MagicMock()
    assert ha.generate(tokenizer, model, "p") == "text"
    assert tokenizer.decode.call_args.kwargs == {"skip_special_tokens": True}
