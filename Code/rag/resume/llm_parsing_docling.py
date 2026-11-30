"""
Resume parsing in two local steps: Docling turns the file (PDF, DOCX, ...) into Markdown, then the LLM parser
(`llm_parsing.ResumeParser`, LM Studio by default) turns that Markdown into JSON. No cloud call and no API key.

Docling has no hosted API; the older version of this file called one that never existed.

    python llm_parsing_docling.py                  # the fictitious data/sample_resume.pdf
    python llm_parsing_docling.py path/to/file.pdf
"""
import json
import os
import sys

from llm_parsing import ResumeParser

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "data", "sample_resume.pdf")


class DoclingResumeParser:
    """Converts a resume file with Docling, then extracts fields with an LLM."""

    def __init__(self, llm_parser=None, converter=None):
        self.llm_parser = llm_parser or ResumeParser()
        self._converter = converter

    @property
    def converter(self):
        if self._converter is None:
            from docling.document_converter import DocumentConverter  # heavy: loaded on first use

            self._converter = DocumentConverter()
        return self._converter

    def to_markdown(self, file_path: str) -> str:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file {file_path} was not found.")
        return self.converter.convert(file_path).document.export_to_markdown()

    def parse_resume(self, file_path: str):
        """Return the parsed resume as a dict, or None when the LLM step fails."""
        return self.llm_parser.parse_resume_text(self.to_markdown(file_path))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    print(f"--- Parsing {os.path.basename(path)} with Docling and the local LLM ---")
    parsed = DoclingResumeParser().parse_resume(path)
    print(json.dumps(parsed, indent=2) if parsed else "Failed to parse the resume (is LM Studio running?).")
