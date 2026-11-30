# Adapted from https://github.com/AI-Engineer-Skool/booktutor-ai/blob/main/booktutor.py
# Ported to LangChain 1.x: the retired ConversationalRetrievalChain is replaced by ConversationalQA from
# docling_book_loader.py, and the LLM is the local OpenAI-compatible server (LM Studio by default).
#
#   python AI-Engineer-Skool_booktutor.py data/sample.pdf
import argparse
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from docling_book_loader import EMBED_MODEL, ConversationalQA, DoclingBookLoader, make_llm  # noqa: E402


def create_book_qa_system(pdf_path: str):
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    total_start_time = time.time()
    print("\n[setup] Initializing Book QA System...")
    index_path = f"{pdf_path}_faiss_index"

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if os.path.exists(index_path):
        print("[setup] Loading existing vector store...")
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        print("[setup] No existing index found. Creating new one...")
        documents = DoclingBookLoader(pdf_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200,
                                                  separators=["\n\n", "\n", " ", ""])
        splits = splitter.split_documents(documents)
        print(f"[ok] Created {len(splits)} chunks")
        vectorstore = FAISS.from_documents(splits, embeddings)
        vectorstore.save_local(index_path)
        print(f"[ok] Vector store saved to {index_path}")

    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5})
    qa_chain = ConversationalQA(make_llm(), retriever)
    print(f"\n[ok] System ready in {time.time() - total_start_time:.2f} seconds")
    return qa_chain


def print_result(result):
    print("\n" + "=" * 80)
    print("RETRIEVED CONTEXT CHUNKS:")
    print("=" * 80)
    for i, doc in enumerate(result["source_documents"], 1):
        print(f"\nCHUNK {i}:")
        print("-" * 40)
        print(doc.page_content)
        print("-" * 40)
    print("\n" + "=" * 80)
    print("LLM RESPONSE:")
    print("=" * 80 + "\n")
    print(result["answer"])
    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Interactive QA system for PDF books")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    args = parser.parse_args()

    if not os.path.exists(args.pdf_path):
        print(f"Error: File '{args.pdf_path}' not found")
        return

    qa_system = create_book_qa_system(args.pdf_path)
    chat_history = []
    print("\nReady to answer questions about your PDF. Type 'quit' to exit.")

    while True:
        question = input("\nAsk a question: ")
        if question.lower() == "quit":
            break
        result = qa_system.invoke({"question": question, "chat_history": chat_history,
                                   "book_name": os.path.basename(args.pdf_path)})
        print_result(result)
        chat_history.append((question, result["answer"]))


if __name__ == "__main__":
    main()
