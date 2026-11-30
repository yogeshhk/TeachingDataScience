"""
Generate question-answer pairs from a document with a local LLM.

The use case: turn government orders (or any document) into Q&A pairs, for an FAQ, a quiz, or training and
evaluation data for a RAG system. The core class has no UI; the command line below is a thin wrapper.

LLM: any OpenAI-compatible server, LM Studio by default.

    LLM_BASE_URL   default http://localhost:1234/v1
    LLM_API_KEY    default lm-studio
    LLM_MODEL      default qwen/qwen3-1.7b   (for Marathi documents a stronger multilingual model gives better pairs)

Usage:

    python qa_generator.py                                   # the sample order in data/, 3 pairs per chunk
    python qa_generator.py path/to/file.pdf -n 5 -o pairs.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "data" / "202306051714265729.pdf"  # a public Maharashtra Home Department order (Marathi)

PROMPT = """You write question-answer pairs from a document for a quiz.

Rules:
- Write exactly {n} pairs.
- Every answer must be stated in the text; do not use outside knowledge.
- Write the questions and answers in the same language as the text.
- Return only a JSON list like [{{"question": "...", "answer": "..."}}], no other text.

Text:
---
{text}
---
/no_think"""


def llm_settings():
    """Return (base_url, api_key, model) from the environment, with LM Studio defaults."""
    return (
        os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        os.environ.get("LLM_API_KEY", "lm-studio"),
        os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
    )


def parse_pairs(reply):
    """Extract a list of {"question", "answer"} dicts from a model reply; tolerant of think blocks and fences."""
    if not reply:
        return []
    text = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    candidates = [text]
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            data = data.get("pairs") or data.get("qa") or [data]
        if isinstance(data, list):
            pairs = []
            for item in data:
                if isinstance(item, dict):
                    q = str(item.get("question", "")).strip()
                    a = str(item.get("answer", "")).strip()
                    if q and a:
                        pairs.append({"question": q, "answer": a})
            return pairs
    return []


def chunk_text(text, max_chars=3000):
    """Split text into chunks of at most max_chars, on blank lines first, then on single lines."""
    text = text.strip()
    if not text:
        return []
    chunks, current = [], ""
    for block in re.split(r"\n\s*\n", text):
        pieces = [block] if len(block) <= max_chars else block.splitlines()
        for piece in pieces:
            piece = piece.strip()
            while len(piece) > max_chars:  # a single very long line
                chunks.append(piece[:max_chars])
                piece = piece[max_chars:]
            if current and len(current) + len(piece) + 1 > max_chars:
                chunks.append(current)
                current = ""
            current = f"{current}\n{piece}".strip() if piece else current
    if current:
        chunks.append(current)
    return chunks


def load_text(path):
    """Text of a .pdf (text layer, via pypdf) or a .txt/.md file."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


class QAPairGenerator:
    """Asks the LLM for question-answer pairs, chunk by chunk."""

    def __init__(self, client=None, model=None, max_chars=3000, temperature=0.2):
        base_url, api_key, env_model = llm_settings()
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key)
        self.client = client
        self.model = model or env_model
        self.max_chars = max_chars
        self.temperature = temperature

    def generate(self, text, n=3):
        """Pairs for one piece of text (truncated to max_chars). An LLM error gives an empty list."""
        prompt = PROMPT.format(n=n, text=text[: self.max_chars])
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=4000,
            )
        except Exception as e:  # server down, model not loaded, ...
            print(f"LLM call failed: {e}", file=sys.stderr)
            return []
        return parse_pairs(response.choices[0].message.content)

    def generate_from_text(self, text, n_per_chunk=3):
        pairs = []
        for i, chunk in enumerate(chunk_text(text, self.max_chars)):
            for pair in self.generate(chunk, n=n_per_chunk):
                pairs.append({**pair, "chunk": i})
        return pairs

    def generate_from_file(self, path, n_per_chunk=3):
        return self.generate_from_text(load_text(path), n_per_chunk=n_per_chunk)


def main(argv=None, generator=None):
    parser = argparse.ArgumentParser(description="Generate question-answer pairs from a document.")
    parser.add_argument("path", nargs="?", default=str(SAMPLE), help="PDF or text file (default: the sample order)")
    parser.add_argument("-n", type=int, default=3, help="pairs per chunk")
    parser.add_argument("-o", "--out", help="write the pairs to this JSON file")
    args = parser.parse_args(argv)

    generator = generator or QAPairGenerator()
    pairs = generator.generate_from_file(args.path, n_per_chunk=args.n)
    if args.out:
        Path(args.out).write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {len(pairs)} pairs to {args.out}")
    else:
        # ensure_ascii keeps the console output safe on any Windows code page
        print(json.dumps(pairs, ensure_ascii=True, indent=2))
    if not pairs:
        print("No pairs: is the LLM server running with a model loaded?", file=sys.stderr)
    return pairs


if __name__ == "__main__":
    main()
