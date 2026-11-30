"""RAG over the PDFs in pdf/ with open-source models only (settings in opensource_settings.py)."""
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex


def main(pdf_dir="pdf/"):
    import opensource_settings

    opensource_settings.configure()
    documents = SimpleDirectoryReader(pdf_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    response = query_engine.query("What are the design goals and give details about it please.")
    print(response)
    return response


if __name__ == "__main__":
    main()
