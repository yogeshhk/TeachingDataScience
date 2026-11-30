"""
Tutorial 10 - LangChain RAG Pipeline
Covers: OpenDataLoaderPDFLoader, splitting, an in-memory vector store, retrieval, and an optional answer from the
local LLM (LM Studio by default: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL).

Needs (all in the genai env): langchain-opendataloader-pdf, langchain-text-splitters, langchain-huggingface,
sentence-transformers, langchain-openai. The PDF conversion needs Java on PATH.

Run:  python tutorial_10_langchain_rag.py
"""

import os
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
QUESTIONS = [
    "What is systems thinking?",
    "What are the four key questions in systems thinking?",
    "How does feedback relate to systems thinking?",
]


def split_documents(docs, chunk_size=500, chunk_overlap=50):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).split_documents(docs)


def build_retriever(chunks, embeddings, k=3):
    """In-memory vector store (no faiss needed) and its retriever."""
    from langchain_core.vectorstores import InMemoryVectorStore

    return InMemoryVectorStore.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": k})


def answer(question, results, llm):
    """One grounded answer from the retrieved chunks."""
    context = "\n\n".join(r.page_content for r in results)
    reply = llm.invoke(f"Answer from the context only.\n\nContext:\n{context}\n\nQuestion: {question} /no_think")
    return reply.content.split("</think>")[-1].strip()


def make_llm():
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=0,
        max_retries=0,
    )


def main():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_opendataloader_pdf import OpenDataLoaderPDFLoader

    # -- Load PDFs via LangChain loader ---------------------------------------
    print("Loading PDFs with OpenDataLoaderPDFLoader ...")
    loader = OpenDataLoaderPDFLoader(
        file_path=[
            str(DATA_DIR / "Systems Thinking in 25 Words or Less.pdf"),
            str(DATA_DIR / "Systems Thinking Four Key Questions.pdf"),
        ],
        format="text",
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} document chunk(s)")
    for d in docs[:2]:
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page", "?")
        print(f"  source={Path(src).name}  page={page}  chars={len(d.page_content)}")

    # -- Split into smaller chunks --------------------------------------------
    chunks = split_documents(docs)
    print(f"\nAfter splitting: {len(chunks)} chunks")

    # -- Vector store with a lightweight embeddings model ----------------------
    print("\nBuilding the vector store (HuggingFace all-MiniLM-L6-v2) ...")
    retriever = build_retriever(chunks, HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
    print(f"Indexed {len(chunks)} chunks")

    llm = make_llm()
    print("\n" + "=" * 60)
    for q in QUESTIONS:
        print(f"\nQ: {q}")
        results = retriever.invoke(q)
        for i, r in enumerate(results, 1):
            src = Path(r.metadata.get("source", "?")).name
            page = r.metadata.get("page", "?")
            snippet = r.page_content.replace("\n", " ")[:120]
            print(f"  [{i}] {src} p.{page}: {snippet}")
        try:
            print(f"  A: {answer(q, results, llm)}")
        except Exception as exc:  # LLM server not running: retrieval still shown
            print(f"  (no answer: LLM server not reachable: {type(exc).__name__})")

    # -- Demonstrate loader with all PDFs in folder ---------------------------
    print("\n" + "=" * 60)
    print("Loading all PDFs in folder ...")
    all_docs = OpenDataLoaderPDFLoader(file_path=[str(DATA_DIR)], format="text").load()
    print(f"Total chunks from folder: {len(all_docs)}")
    total_chars = sum(len(d.page_content) for d in all_docs)
    print(f"Total characters        : {total_chars:,}")


if __name__ == "__main__":
    main()
