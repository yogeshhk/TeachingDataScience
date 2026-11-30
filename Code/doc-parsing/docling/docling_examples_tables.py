# Adapted from https://medium.com/@scholarly360/docling-first-impression-a866a83ac694
# Convert a PDF to Markdown and text, then export every table of another PDF as CSV and HTML into scratch/.
#
#   python docling_examples_tables.py
from pathlib import Path
from pprint import pprint

import pandas as pd
from docling.document_converter import DocumentConverter

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data" / "sample.pdf"
TABLE_DOC = HERE / "data" / "table.pdf"
OUTPUT_DIR = HERE / "scratch"  # git-ignored


def export_tables(conv_res, output_dir=OUTPUT_DIR):
    """Write each table as CSV and HTML; return the written paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = conv_res.input.file.stem
    written = []
    for table_ix, table in enumerate(conv_res.document.tables):
        table_df: pd.DataFrame = table.export_to_dataframe(doc=conv_res.document)
        print(f"## Table {table_ix}")
        print(table_df.to_markdown())
        csv_path = output_dir / f"{stem}-table-{table_ix + 1}.csv"
        table_df.to_csv(csv_path)
        html_path = output_dir / f"{stem}-table-{table_ix + 1}.html"
        html_path.write_text(table.export_to_html(doc=conv_res.document), encoding="utf-8")
        written += [csv_path, html_path]
    return written


def main():
    converter = DocumentConverter()
    result = converter.convert(SOURCE)
    pprint(result.document.export_to_markdown())
    pprint(result.document.export_to_text())
    export_tables(converter.convert(TABLE_DOC))


if __name__ == "__main__":
    main()
