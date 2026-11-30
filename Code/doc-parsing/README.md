# Document parsing

Turning PDFs and scans into text, tables and structure, the step before any RAG system
([`../rag/`](../rag/)).

| Folder | Library | Covers | Tests |
|---|---|---|---|
| [`docling/`](docling/) | [Docling](https://github.com/docling-project/docling) | Simple and custom conversion, tables, scanned PDFs, LangChain and LlamaIndex loaders, and a Streamlit book-QA app over a core loader | 22 |
| [`opendataloader/`](opendataloader/) | [opendataloader-pdf](https://github.com/opendataloader-project/opendataloader-pdf) | A numbered tutorial suite: extraction, output formats, JSON structure, tables, images, batches, sanitising, structure tree, OCR, LangChain RAG | 15, plus one real conversion when Java is on PATH |

Both run offline once their models are downloaded; answers come from a local OpenAI-compatible server (LM Studio by
default, see each README). On Windows without Developer Mode, set `HF_HUB_DISABLE_SYMLINKS=1` before Docling's first
model download (the Hugging Face cache cannot create symlinks otherwise). Run the tests from each folder with
`conda run -n genai python -m pytest -q`; they never convert a real document except the Java-gated one.
