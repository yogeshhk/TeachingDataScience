# Adapted from https://medium.com/@scholarly360/docling-first-impression-a866a83ac694
# OCR a scanned PDF with Docling and print the Markdown.
#
#   python docling_examples_scanned_pdfs.py
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

HERE = Path(__file__).resolve().parent
INPUT_DOC = HERE / "data" / "scanned.pdf"


def make_ocr_converter():
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.do_cell_matching = True
    # Other OCR engines: TesseractOcrOptions, TesseractCliOcrOptions, OcrMacOptions (Mac only)
    pipeline_options.ocr_options = EasyOcrOptions(force_full_page_ocr=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)})


def main():
    print(make_ocr_converter().convert(INPUT_DOC).document.export_to_markdown())


if __name__ == "__main__":
    main()
