# OpenDataLoader PDF: Tutorial Suite

Sample programs covering the major features of
[opendataloader-pdf](https://github.com/opendataloader-project/opendataloader-pdf)
(v2.4.1, Apache 2.0).

## Prerequisites

| Requirement | Notes |
|---|---|
| Java 11+ on PATH | `conda install -n genai -c conda-forge openjdk=11`; not yet installed in `genai` (every conversion needs it) |
| `opendataloader-pdf` | already in `genai` conda env |
| `langchain-opendataloader-pdf` | already in `genai` conda env (the LangChain RAG tutorial only) |

For a fresh environment instead: `conda env create -f environment.yml` (includes `openjdk`).

## Test data (`data/`)

| File | Content |
|---|---|
| `sample.pdf` | Generic multi-page document |
| `Systems Thinking in 25 Words or Less.pdf` | Well-structured text document |
| `Systems Thinking Four Key Questions.pdf` | Multi-heading structured document |
| `NVIDIAAn.pdf` | Corporate document with images and URLs |
| `table.pdf` | Document with tabular data |
| `scanned.pdf` | Image-only scanned PDF (needs OCR) |

## Tutorials

| File | Feature | Key parameter(s) |
|------|---------|-----------------|
| `tutorial_01_basic_extraction.py` | Single-file Markdown + text | `format="markdown"`, `format="text"` |
| `tutorial_02_output_formats.py` | All four output formats | `format="markdown,json,html,text"` |
| `tutorial_03_json_structure.py` | JSON schema analysis: element types, headings, bounding boxes, fonts | `format="json"` |
| `tutorial_04_table_extraction.py` | Table element isolation | `format="json,markdown"` on `table.pdf` |
| `tutorial_05_image_extraction.py` | Image output modes | `image_output="off/external/embedded"`, `image_format="png/jpeg"` |
| `tutorial_06_batch_processing.py` | Whole-folder vs file-list batch | `input_path=[folder]` vs `input_path=[list]` |
| `tutorial_07_sanitization.py` | PII scrubbing for AI safety | `sanitize=True` |
| `tutorial_08_struct_tree.py` | Native PDF tags + tagged-PDF export | `use_struct_tree=True`, `format="tagged-pdf"` |
| `tutorial_09_scanned_ocr.py` | OCR for scanned PDFs (hybrid mode) | `hybrid="docling-fast"` |
| `tutorial_10_langchain_rag.py` | LangChain RAG pipeline: loader, splitter, in-memory vector store, optional answer from the local LLM | `OpenDataLoaderPDFLoader` |

Every tutorial keeps its run code in `main()`, so importing one does nothing. The RAG tutorial answers with any
OpenAI-compatible server, LM Studio by default (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`); without a server it still
shows the retrieved chunks.

## Running

```bash
cd Code/doc-parsing/opendataloader
conda run -n genai python tutorial_01_basic_extraction.py

# all tutorials except the OCR one (bash)
for f in tutorial_0[1-8]_*.py tutorial_10_*.py; do conda run -n genai python "$f"; done

# offline tests (a real conversion runs only when Java is on PATH, otherwise it is skipped)
conda run -n genai python -m pytest -q
```

Each tutorial writes its output under `output/<nn>_<name>/` (git-ignored).

## OCR tutorial: special setup

`tutorial_09_scanned_ocr.py` requires the hybrid backend running in a **separate terminal**:

```bash
conda run -n genai opendataloader-pdf-hybrid --port 5002 --force-ocr
```

Then in another terminal run the tutorial. The script prints instructions if the backend is not reachable.

## Output formats reference

| Format | File ext | Best for |
|--------|----------|---------|
| `markdown` | `.md` | LLM context / RAG ingestion |
| `json` | `.json` | Structured access (bounding boxes, element types) |
| `html` | `.html` | Web display |
| `text` | `.txt` | Plain string processing |
| `tagged-pdf` | `.pdf` | Accessibility-compliant PDF/UA output |
| `annotated-pdf` | `.pdf` | Visual debugging of detected structure |
