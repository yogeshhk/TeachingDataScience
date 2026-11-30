# Adapted from https://medium.com/@scholarly360/docling-first-impression-a866a83ac694
# Docling as a LangChain document loader, then a small RAG chain.
# Ported to LangChain 1.x: an in-memory vector store (no Milvus server or package needed) and the local
# OpenAI-compatible LLM (LM Studio by default: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL) instead of a cloud endpoint.
#
#   python docling_examples_langchain.py
import os
from pathlib import Path
from typing import Iterable, Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document as LCDocument
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

HERE = Path(__file__).resolve().parent
FILE_PATH = HERE / "data" / "sample.pdf"  # a contract
HF_EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"

PROMPT = PromptTemplate.from_template(
    "Context information is below.\n---------------------\n{context}\n---------------------\n"
    "Given the context information and not prior knowledge, answer the query.\nQuery: {question}\nAnswer: /no_think\n"
)


class DoclingPDFLoader(BaseLoader):
    def __init__(self, file_path, converter=None) -> None:
        self._file_paths = file_path if isinstance(file_path, list) else [file_path]
        self._converter = converter

    def lazy_load(self) -> Iterator[LCDocument]:
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        for source in self._file_paths:
            dl_doc = self._converter.convert(source).document
            yield LCDocument(page_content=dl_doc.export_to_markdown(), metadata={"source": str(source)})


def format_docs(docs: Iterable[LCDocument]):
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, llm):
    return {"context": retriever | format_docs, "question": RunnablePassthrough()} | PROMPT | llm | StrOutputParser()


def main():
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = DoclingPDFLoader(file_path=str(FILE_PATH)).load()
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    vectorstore = InMemoryVectorStore.from_documents(splits, HuggingFaceEmbeddings(model_name=HF_EMBED_MODEL_ID))
    llm = ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=0,
    )
    rag_chain = build_rag_chain(vectorstore.as_retriever(), llm)
    for question in ["Explain Duties?", "What about insurance?"]:
        print(f"Q: {question}\nA: {rag_chain.invoke(question)}\n")


if __name__ == "__main__":
    main()
