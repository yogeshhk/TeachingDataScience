"""
Docling demo: convert a PDF to Markdown.

    python docling_demo.py                     # the fictitious sample resume in data/
    python docling_demo.py path/or/url.pdf     # any local PDF or a URL (a URL needs the network)

The first run downloads Docling's layout models into the Hugging Face cache. On Windows without Developer Mode the
cache cannot create symlinks (WinError 1314); set HF_HUB_DISABLE_SYMLINKS=1 before the first run to copy instead.
"""
import os
import sys

from docling.document_converter import DocumentConverter

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "data", "sample_resume.pdf")  # fictitious resume; never commit a real person's resume


def to_markdown(source):
    return DocumentConverter().convert(source).document.export_to_markdown()


if __name__ == "__main__":
    print(to_markdown(sys.argv[1] if len(sys.argv) > 1 else DEFAULT))
