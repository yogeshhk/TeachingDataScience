"""
Resume parsing with any OpenAI-compatible chat server.

Default: LM Studio on this machine (no key, no cloud). Settings come from the environment:

    LLM_BASE_URL   default http://localhost:1234/v1
    LLM_API_KEY    default lm-studio
    LLM_MODEL      default qwen/qwen3-1.7b

For a cloud server (Groq, OpenAI, ...) set all three, for example
LLM_BASE_URL=https://api.groq.com/openai/v1 with a model id from that provider's current model list.

    python llm_parsing.py              # parses a built-in fictitious resume
"""
import json
import os
import re

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_MODEL = "qwen/qwen3-1.7b"

PROMPT = """You are an expert resume parser. Extract the following information from the resume text below:
- Name
- Contact Information (Email, Phone)
- Summary
- Work Experience (Job Title, Company, Dates, Responsibilities)
- Education (Degree, University, Graduation Year)
- Skills

Return only one JSON object, no other text.

Resume Text:
---
{resume_text}
---
"""


def llm_settings():
    """Return (base_url, api_key, model) from the environment, with LM Studio defaults."""
    return (
        os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        os.environ.get("LLM_API_KEY", DEFAULT_API_KEY),
        os.environ.get("LLM_MODEL", DEFAULT_MODEL),
    )


def extract_json(text):
    """Parse a JSON object from a model reply; tolerates <think> blocks, code fences and chatter."""
    if text is None:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except ValueError:
            return None
    return None


class ResumeParser:
    """Turns resume text into a dict through an OpenAI-compatible chat completion."""

    def __init__(self, client=None, model=None, json_mode=False):
        base_url, api_key, env_model = llm_settings()
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key)
        self.client = client
        self.model = model or env_model
        # LM Studio rejects response_format json_object, so it is only sent when a subclass asks for it.
        self.json_mode = json_mode

    def parse_resume_text(self, resume_text: str):
        """Return the parsed resume as a dict, or None when the call or the JSON parse fails."""
        kwargs = dict(
            messages=[{"role": "user", "content": PROMPT.format(resume_text=resume_text)}],
            model=self.model,
            temperature=0,
        )
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            chat_completion = self.client.chat.completions.create(**kwargs)
            return extract_json(chat_completion.choices[0].message.content)
        except Exception as e:  # network, server or model errors
            print(f"An error occurred during the LLM call: {e}")
            return None


SAMPLE_RESUME = """
Jane Smith
Data Scientist
jane.smith@example.com | (000) 000-0000

Summary:
Data Scientist with 5 years of experience in machine learning and data analysis.

Experience:
- Senior Data Scientist, TechCorp (2020-Present)
  - Led projects on predictive modeling.
- Data Analyst, Data Inc. (2018-2020)
  - Analyzed large datasets to extract insights.

Education:
- M.S. in Computer Science, University of Tech (2018)

Skills: Python, R, Machine Learning, SQL
"""

if __name__ == "__main__":
    parser = ResumeParser()
    print(f"--- Parsing a fictitious resume with {parser.model} ---")
    parsed = parser.parse_resume_text(SAMPLE_RESUME)
    print(json.dumps(parsed, indent=2) if parsed else "Failed to parse the resume (is LM Studio running?).")
