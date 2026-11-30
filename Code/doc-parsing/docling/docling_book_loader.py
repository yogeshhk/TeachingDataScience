"""
Book QA core: Docling parses a PDF, LangChain chunks and indexes it (FAISS), and an LLM answers questions with the
chat history in mind. No UI here; `streamlit_app.py` and `AI-Engineer-Skool_booktutor.py` sit on top.

LLM: any OpenAI-compatible server, LM Studio by default (LLM_BASE_URL default http://localhost:1234/v1, LLM_API_KEY
default lm-studio, LLM_MODEL default qwen/qwen3-1.7b).

`ConversationalQA` replaces LangChain's retired `ConversationalRetrievalChain`: it rewrites a follow-up question into
a standalone one using the chat history, retrieves, and answers. Same inputs and outputs as the old chain.
"""
import os
import re
import time
import warnings
from typing import Iterator

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=UserWarning)

from langchain_core.document_loaders import BaseLoader  # noqa: E402
from langchain_core.documents import Document as LCDocument  # noqa: E402
from langchain_core.prompts import PromptTemplate  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ANSWER_TEMPLATE = """You are a helpful assistant answering questions about the book: {book_name}.

Use the following context to answer the question: {context}

Question: {question}

Answer the question accurately and concisely based on the context provided. /no_think"""

CONDENSE_TEMPLATE = """Given the conversation below and a follow-up question, rewrite the follow-up question as one
standalone question. Return only the question. /no_think

Conversation:
{history}

Follow-up question: {question}
Standalone question:"""


def make_llm(temperature=0):
    """Chat model on the configured OpenAI-compatible server."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=temperature,
    )


def clean_reply(text):
    """Drop a <think>...</think> block that some local models emit."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class ConversationalQA:
    """History-aware retrieval QA: invoke({"question", "chat_history", "book_name"}) -> {"answer", "source_documents"}."""

    def __init__(self, llm, retriever, prompt=None):
        self.llm = llm
        self.retriever = retriever
        self.prompt = prompt or PromptTemplate.from_template(ANSWER_TEMPLATE)

    def _standalone(self, question, history):
        if not history:
            return question
        lines = "\n".join(f"Human: {q}\nAssistant: {a}" for q, a in history)
        reply = self.llm.invoke(CONDENSE_TEMPLATE.format(history=lines, question=question)).content
        return clean_reply(reply) or question

    def invoke(self, inputs):
        question = inputs["question"]
        standalone = self._standalone(question, inputs.get("chat_history") or [])
        docs = self.retriever.invoke(standalone)
        context = "\n\n".join(d.page_content for d in docs)
        prompt = self.prompt.format(book_name=inputs.get("book_name", "the book"), context=context,
                                    question=standalone)
        answer = clean_reply(self.llm.invoke(prompt).content)
        return {"question": question, "answer": answer, "source_documents": docs}


def make_converter(num_threads=8):
    """Docling converter with OCR and table structure on."""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options = AcceleratorOptions(num_threads=num_threads, device=AcceleratorDevice.AUTO)
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True
    pipeline_options.table_structure_options.do_cell_matching = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)})


class DoclingBookLoader(BaseLoader):
    """LangChain loader: one Markdown document per PDF, converted by Docling."""

    def __init__(self, file_path: str, converter=None) -> None:
        self.file_path = file_path
        self.converter = converter or make_converter()

    def lazy_load(self) -> Iterator[LCDocument]:
        print(f"\n[book] Processing: {self.file_path}")
        process_start = time.time()
        docling_doc = self.converter.convert(self.file_path).document
        process_time = time.time() - process_start
        print(f"[ok] Book processed in {process_time:.2f} seconds")

        convert_start = time.time()
        text = docling_doc.export_to_markdown()
        convert_time = time.time() - convert_start
        print(f"[ok] Markdown export in {convert_time:.2f} seconds")

        metadata = {"source": self.file_path, "format": "book",
                    "process_time": process_time, "convert_time": convert_time}
        yield LCDocument(page_content=text, metadata=metadata)

    def get_docling_document(self, file_path: str = None):
        """Return the raw Docling document for display."""
        return self.converter.convert(file_path or self.file_path).document


class BookQASystem:
    def __init__(self, llm=None, embeddings=None):
        self.vectorstore = None
        self.qa_chain = None
        self.embeddings = embeddings
        self.llm = llm
        self.chat_history = []

    def initialize_embeddings(self):
        """Initialize the embedding model."""
        if self.embeddings is None:
            from langchain_huggingface import HuggingFaceEmbeddings

            self.embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        return self.embeddings

    def create_vectorstore(self, pdf_path: str, progress_callback=None):
        """Create or load the FAISS vector store for a PDF (saved beside it as <pdf>_faiss_index)."""
        from langchain_community.vectorstores import FAISS

        def report(message):
            if progress_callback:
                progress_callback(message)

        report("Initializing embedding model...")
        self.initialize_embeddings()
        index_path = f"{pdf_path}_faiss_index"

        if os.path.exists(index_path):
            report("Loading existing vector store...")
            self.vectorstore = FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)
        else:
            report("Creating new vector store...")
            documents = DoclingBookLoader(pdf_path).load()
            report("Splitting document into chunks...")
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200,
                                                      separators=["\n\n", "\n", " ", ""])
            splits = splitter.split_documents(documents)
            report("Building vector store and creating embeddings...")
            self.vectorstore = FAISS.from_documents(splits, self.embeddings)
            report("Saving vector store...")
            self.vectorstore.save_local(index_path)
        return self.vectorstore

    def create_qa_chain(self, book_name: str = None):
        """Create the QA chain over the vector store."""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore first.")
        retriever = self.vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5})
        self.qa_chain = ConversationalQA(self.llm or make_llm(), retriever)
        return self.qa_chain

    def ask_question(self, question: str, book_name: str):
        """Ask a question to the QA system."""
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Call create_qa_chain first.")
        result = self.qa_chain.invoke({"question": question, "chat_history": self.chat_history,
                                       "book_name": book_name})
        self.chat_history.append((question, result["answer"]))
        return result

    def reset_chat_history(self):
        """Reset the chat history."""
        self.chat_history = []
