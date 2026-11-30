"""Offline tests for indic_local.py: the LLM client is mocked and nothing is downloaded."""
import os
import sys
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import indic_local as il  # noqa: E402


def fake_client(text):
    client = MagicMock()
    client.chat.completions.create.return_value.choices[0].message.content = text
    return client


def test_lm_studio_defaults(monkeypatch):
    for var in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    assert il.llm_settings() == ("http://localhost:1234/v1", "lm-studio", "qwen/qwen3-1.7b")
    with patch("openai.OpenAI") as cls:
        il.LocalIndicLLM()
    cls.assert_called_once_with(base_url="http://localhost:1234/v1", api_key="lm-studio")


def test_env_model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some-indic-model")
    assert il.LocalIndicLLM(client=MagicMock()).model == "some-indic-model"


@pytest.mark.parametrize("code,name", [("mr", "Marathi"), ("hi-IN", "Hindi"), ("Tamil", "Tamil"), ("EN", "English")])
def test_language_name(code, name):
    assert il.language_name(code) == name


def test_unknown_language():
    with pytest.raises(ValueError):
        il.language_name("xx")


def test_translate_prompt_and_cleanup():
    client = fake_client("<think>hmm</think>\n\"\u0936\u0941\u092d \u0938\u0915\u093e\u0933\"")
    llm = il.LocalIndicLLM(client=client, model="m")
    assert llm.translate("Good morning", target="mr") == "\u0936\u0941\u092d \u0938\u0915\u093e\u0933"
    kwargs = client.chat.completions.create.call_args.kwargs
    prompt = kwargs["messages"][0]["content"]
    assert "from English to Marathi" in prompt and "Good morning" in prompt
    assert kwargs["model"] == "m"


def test_chat_with_language_adds_system_message():
    client = fake_client("answer")
    il.LocalIndicLLM(client=client).chat("question?", language="hi")
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert messages[0] == {"role": "system", "content": "Answer in Hindi."}
    assert messages[1]["content"].startswith("question?")


def test_main_translate_prints_utf8(capsys):
    llm = il.LocalIndicLLM(client=fake_client("\u0928\u092e\u0938\u094d\u0915\u093e\u0930"))
    assert il.main(["translate", "Hello", "--to", "mr"], llm=llm) == "\u0928\u092e\u0938\u094d\u0915\u093e\u0930"


def test_main_reports_server_down(capsys):
    client = MagicMock()
    client.chat.completions.create.side_effect = ConnectionError("down")
    assert il.main(["chat", "hi"], llm=il.LocalIndicLLM(client=client)) is None
    assert "LM Studio" in capsys.readouterr().err


def test_cached_pipeline_never_downloads():
    with patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
         patch("transformers.pipeline") as pipe:
        assert il.cached_pipeline("someone/not-downloaded") is None
    pipe.assert_not_called()


def test_cached_pipeline_uses_local_files_only():
    with patch("huggingface_hub.try_to_load_from_cache", return_value="C:/cache/config.json"), \
         patch("transformers.pipeline") as pipe:
        il.cached_pipeline("org/model")
    assert pipe.call_args.kwargs["model_kwargs"] == {"local_files_only": True}
