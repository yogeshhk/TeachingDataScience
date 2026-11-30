# Adapted from https://docling-project.github.io/docling/examples/minimal/
# Convert one document (local path or URL) to Markdown.
#
#   python docling_examples_simple_conversion.py                 # the Docling technical report (needs network)
#   python docling_examples_simple_conversion.py data/sample.pdf
import sys

from docling.document_converter import DocumentConverter

DEFAULT_SOURCE = "https://arxiv.org/pdf/2408.09869"  # Docling Technical Report


def main(source=DEFAULT_SOURCE):
    doc = DocumentConverter().convert(source=source).document
    print(doc.export_to_markdown())  # starts with "## Docling Technical Report"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SOURCE)
