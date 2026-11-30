"""
Optional cloud variant of the resume parser that uses the native Groq SDK.

The local default is `llm_parsing.ResumeParser` (LM Studio). Groq retires model ids often, so this file has no default
model: pass `model=` or set GROQ_MODEL to an id from https://console.groq.com/docs/models.

    set GROQ_API_KEY=...  and  set GROQ_MODEL=...
    python llm_parsing_groq.py
"""
import json
import os

from groq import Groq

from llm_parsing import ResumeParser, SAMPLE_RESUME


class GroqResumeParser(ResumeParser):
    """Resume parser on Groq's API, with JSON mode on."""

    def __init__(self, api_key: str, model: str = None):
        if not api_key:
            raise ValueError("API key cannot be empty.")
        model = model or os.environ.get("GROQ_MODEL")
        if not model:
            raise ValueError("Groq model id is required: pass model= or set GROQ_MODEL "
                             "(see https://console.groq.com/docs/models).")
        super().__init__(client=Groq(api_key=api_key), model=model, json_mode=True)


if __name__ == "__main__":
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or not os.environ.get("GROQ_MODEL"):
        print("Set GROQ_API_KEY and GROQ_MODEL first, or use llm_parsing.py for the local LM Studio parser.")
    else:
        parser = GroqResumeParser(api_key=api_key)
        print(f"--- Parsing a fictitious resume with Groq ({parser.model}) ---")
        parsed = parser.parse_resume_text(SAMPLE_RESUME)
        print(json.dumps(parsed, indent=2) if parsed else "Failed to parse the resume.")
