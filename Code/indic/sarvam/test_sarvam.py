"""Offline tests for the Sarvam examples: the SDK client is mocked or never called; no key, no network."""
import importlib.util
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import savamai_testing as st  # noqa: E402

CHEATSHEETS = sorted(p.name for p in (HERE / "cheatsheet").glob("*.py"))


def test_client_needs_key(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(ValueError):
        st.initialize_client()


def test_translate_uses_text_api():
    client = MagicMock()
    client.text.translate.return_value.translated_text = "translated"
    assert st.translate_text(client, "Hello", target_lang="mr-IN") == "translated"
    kwargs = client.text.translate.call_args.kwargs
    assert kwargs == {"input": "Hello", "source_language_code": "en-IN", "target_language_code": "mr-IN",
                      "model": "mayura:v1"}


def test_chat_helpers():
    client = MagicMock()
    client.chat.completions.return_value.choices[0].message.content = "ok"
    assert st.generate_text(client, "poem") == "ok"
    assert st.summarize_text(client, "long text") == "ok"
    assert st.ask_question(client, "ctx", "q?") == "ok"
    assert client.chat.completions.call_args.kwargs["model"] == "sarvam-m"


def test_errors_return_none():
    client = MagicMock()
    client.chat.completions.side_effect = RuntimeError("401")
    client.text.translate.side_effect = RuntimeError("401")
    assert st.generate_text(client, "x") is None
    assert st.translate_text(client, "x") is None


def test_translate_signature_matches_sdk():
    import inspect

    from sarvamai import SarvamAI

    params = inspect.signature(SarvamAI(api_subscription_key="test").text.translate).parameters
    assert {"input", "source_language_code", "target_language_code", "model"} <= set(params)


@pytest.mark.parametrize("filename", CHEATSHEETS)
def test_cheatsheet_imports_offline(filename, monkeypatch, tmp_path):
    """Each cheatsheet builds its client at import (no network) and keeps its calls in functions."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-not-real")
    monkeypatch.chdir(tmp_path)  # the call-analytics cheatsheet creates an output folder at import
    # some cheatsheets read an input file and a language from the command line at import time
    monkeypatch.setattr(sys, "argv", [filename, str(HERE / "README.md"), "mr-IN"])
    name = "cs_" + filename[:-3]
    spec = importlib.util.spec_from_file_location(name, HERE / "cheatsheet" / filename)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as exc:
        pytest.skip(f"optional dependency missing: {exc}")
    functions = [n for n, v in vars(module).items() if callable(v) and getattr(v, "__module__", None) == name]
    assert functions, "the cheatsheet should keep its API calls inside functions"


def test_hf_script_imports_light_and_cache_only():
    import huggingface_apis as ha

    with patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError("not cached")) as tok:
        assert ha.main([]) is None
    assert tok.call_args.kwargs["local_files_only"] is True
