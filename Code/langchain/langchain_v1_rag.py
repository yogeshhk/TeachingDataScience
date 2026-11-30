"""Retrieval-augmented generation over a local PDF, all on your own computer.

PDF -> chunks -> local HuggingFace embeddings -> Chroma (in memory) -> retriever -> prompt -> local LLM.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from local_llm import get_llm

PDF_PATH = "data/ag-studio.pdf"

PROMPT = ChatPromptTemplate.from_template("""
Answer the question based ONLY on the following context:
{context}

Question: {question}
""")


def format_docs(docs):
    # retriever | format_docs makes the model get text, not Document objects
    return "\n\n".join(doc.page_content for doc in docs)


def build_retriever(pdf_path=PDF_PATH, embeddings=None, k=3):
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    docs = PyPDFLoader(pdf_path).load()
    splits = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100).split_documents(docs)
    if embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings, collection_name="local-pdf-rag")
    return vectorstore.as_retriever(search_kwargs={"k": k})


def build_chain(retriever, llm):
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


def main(llm=None, retriever=None):
    chain = build_chain(retriever or build_retriever(), llm or get_llm())
    response = chain.invoke("What is the main topic of this document?")
    print(response)
    return response


if __name__ == "__main__":
    main()
