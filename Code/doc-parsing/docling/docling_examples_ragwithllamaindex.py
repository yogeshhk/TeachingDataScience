# Adapted from https://docling-project.github.io/docling/examples/rag_llamaindex/
# Docling to Markdown, LlamaIndex Markdown nodes in an in-memory Chroma collection, answers from the local
# OpenAI-compatible LLM (LM Studio by default: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).
# The original used llama-index-readers-docling; this version converts with Docling directly, so that package is not
# needed.
#
#   python docling_examples_ragwithllamaindex.py
import os
from pathlib import Path
from warnings import filterwarnings

filterwarnings(action="ignore", category=UserWarning, module="pydantic")
filterwarnings(action="ignore", category=FutureWarning, module="easyocr")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data" / "NVIDIAAn.pdf"
QUERY = "What is NVIDIA's outlook for the first quarter of fiscal 2026?"


def docling_markdown_documents(source, converter=None):
    """Convert a file with Docling and wrap the Markdown in a LlamaIndex Document."""
    from llama_index.core import Document

    if converter is None:
        from docling.document_converter import DocumentConverter

        converter = DocumentConverter()
    markdown = converter.convert(str(source)).document.export_to_markdown()
    return [Document(text=markdown, metadata={"source": str(source)})]


def make_llm():
    from llama_index.llms.openai_like import OpenAILike

    return OpenAILike(
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        api_base=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        is_chat_model=True,
        context_window=8192,
        temperature=0.3,
    )


def build_query_engine(documents, embed_model, llm):
    import chromadb
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import MarkdownNodeParser
    from llama_index.vector_stores.chroma import ChromaVectorStore

    # EphemeralClient is purely in memory; PersistentClient would also save to disk
    collection = chromadb.EphemeralClient().get_or_create_collection("quickstart")
    index = VectorStoreIndex.from_documents(
        documents=documents,
        transformations=[MarkdownNodeParser()],
        storage_context=StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=collection)),
        embed_model=embed_model,
    )
    return index.as_query_engine(llm=llm, similarity_top_k=3, response_mode="compact")


def main():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    engine = build_query_engine(docling_markdown_documents(SOURCE),
                                HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5"), make_llm())
    result = engine.query(QUERY + " /no_think")
    print(f"Q: {QUERY}\nA: {result.response.strip()}\n\nSources:")
    print([(n.text[:200], n.metadata) for n in result.source_nodes])


if __name__ == "__main__":
    main()
