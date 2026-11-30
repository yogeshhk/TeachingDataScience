"""Get it running: load the PDFs in pdf/, index them, ask one question (local models, see local_models.py)."""
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

from local_models import configure_settings


def main(pdf_dir="pdf/"):
    configure_settings()
    documents = SimpleDirectoryReader(pdf_dir).load_data()
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine()
    response = query_engine.query("What are the design goals and give details about it please.")
    print(response)
    return response


if __name__ == "__main__":
    main()
