"""
Indian-language translation and text generation that runs on this machine, with no API key and no cloud call.

Two backends:

1. LM Studio (default): any OpenAI-compatible server on this machine.
       LLM_BASE_URL   default http://localhost:1234/v1
       LLM_API_KEY    default lm-studio
       LLM_MODEL      default qwen/qwen3-1.7b
   Load a model that knows Indian languages (for example a Gemma 2 instruct model) in LM Studio and set LLM_MODEL to
   the id LM Studio shows for it. Small general models translate into Hindi or Marathi only roughly.

2. Hugging Face transformers, only from the local cache: `cached_pipeline(repo_id)` loads a model with
   local_files_only=True when it is already downloaded, and returns None otherwise. It never downloads.

Usage:

    python indic_local.py translate "Good morning, how are you?" --to mr
    python indic_local.py translate "नमस्कार, तुम्ही कसे आहात?" --source mr --to en
    python indic_local.py chat "भारतातील सर्वात लांब नदी कोणती?"
"""
import argparse
import os
import re
import sys

LANGUAGES = {
    "en": "English", "hi": "Hindi", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "kn": "Kannada",
    "ml": "Malayalam", "od": "Odia", "pa": "Punjabi", "ta": "Tamil", "te": "Telugu", "ur": "Urdu", "sa": "Sanskrit",
}

TRANSLATE_PROMPT = """Translate the text below from {source} to {target}.
Keep technical terms, names and numbers as they are. Return only the translation, nothing else. /no_think

{text}"""


def llm_settings():
    """Return (base_url, api_key, model) from the environment, with LM Studio defaults."""
    return (
        os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        os.environ.get("LLM_API_KEY", "lm-studio"),
        os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
    )


def language_name(code_or_name):
    """'mr' or 'mr-IN' or 'Marathi' -> 'Marathi'."""
    key = code_or_name.split("-")[0].lower()
    if key in LANGUAGES:
        return LANGUAGES[key]
    names = {v.lower(): v for v in LANGUAGES.values()}
    if code_or_name.lower() in names:
        return names[code_or_name.lower()]
    raise ValueError(f"Unknown language: {code_or_name}. Known codes: {', '.join(sorted(LANGUAGES))}")


def clean_reply(text):
    """Drop a <think>...</think> block and surrounding quotes or whitespace."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    return text.strip().strip('"').strip()


class LocalIndicLLM:
    """Translation and chat in Indian languages through a local OpenAI-compatible server."""

    def __init__(self, client=None, model=None, temperature=0.2, max_tokens=1000):
        base_url, api_key, env_model = llm_settings()
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key)
        self.client = client
        self.model = model or env_model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _complete(self, messages):
        response = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens
        )
        return clean_reply(response.choices[0].message.content)

    def translate(self, text, target="mr", source="en"):
        prompt = TRANSLATE_PROMPT.format(source=language_name(source), target=language_name(target), text=text)
        return self._complete([{"role": "user", "content": prompt}])

    def chat(self, prompt, language=None):
        """Answer a prompt; with `language`, ask for the answer in that language."""
        messages = []
        if language:
            messages.append({"role": "system", "content": f"Answer in {language_name(language)}."})
        messages.append({"role": "user", "content": prompt + " /no_think"})
        return self._complete(messages)


def is_cached(repo_id, filename="config.json"):
    """True when the Hugging Face cache already holds `filename` of `repo_id` (no network call)."""
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(repo_id, filename), str)


def cached_pipeline(repo_id, task="text-generation"):
    """A transformers pipeline loaded only from the local cache; None when the model is not downloaded."""
    if not is_cached(repo_id):
        return None
    from transformers import pipeline

    return pipeline(task, model=repo_id, model_kwargs={"local_files_only": True})


def main(argv=None, llm=None):
    parser = argparse.ArgumentParser(description="Offline Indian-language translation and chat (LM Studio).")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("translate", help="translate text")
    t.add_argument("text")
    t.add_argument("--to", default="mr", help="target language code (default mr)")
    t.add_argument("--source", default="en", help="source language code (default en)")
    c = sub.add_parser("chat", help="ask a question")
    c.add_argument("prompt")
    c.add_argument("--language", help="answer language code")
    args = parser.parse_args(argv)

    llm = llm or LocalIndicLLM()
    try:
        if args.command == "translate":
            result = llm.translate(args.text, target=args.to, source=args.source)
        else:
            result = llm.chat(args.prompt, language=args.language)
    except Exception as e:  # server down or model not loaded
        print(f"LLM call failed ({type(e).__name__}): is LM Studio running with a model loaded?", file=sys.stderr)
        return None
    # UTF-8 output so Devanagari and other scripts print on any Windows console code page
    sys.stdout.buffer.write((result + "\n").encode("utf-8"))
    sys.stdout.flush()
    return result


if __name__ == "__main__":
    main()
