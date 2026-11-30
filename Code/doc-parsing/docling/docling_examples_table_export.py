# Adapted from https://docling-project.github.io/docling/examples/export_tables/
# Export every table of a PDF as CSV and HTML into scratch/ (git-ignored).
#
#   python docling_examples_table_export.py
import logging
import time
from pathlib import Path

from docling.document_converter import DocumentConverter

from docling_examples_tables import export_tables

_log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
INPUT_DOC = HERE / "data" / "NVIDIAAn.pdf"
OUTPUT_DIR = HERE / "scratch"


def main():
    logging.basicConfig(level=logging.INFO)
    start_time = time.time()
    conv_res = DocumentConverter().convert(INPUT_DOC)
    written = export_tables(conv_res, OUTPUT_DIR)
    _log.info(f"Converted and exported {len(written)} files in {time.time() - start_time:.2f} seconds.")


if __name__ == "__main__":
    main()
