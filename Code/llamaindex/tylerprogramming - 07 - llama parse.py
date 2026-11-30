"""LlamaParse: parse PDFs into Markdown, then index and query them.

LlamaParse is a hosted LlamaCloud service: it is the one cloud step here and needs LLAMA_CLOUD_API_KEY
in the environment (never in code). Indexing and answering run locally (see local_models.py).
"""
import os

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

from local_models import configure_settings


def main():
    import nest_asyncio
    from llama_parse import LlamaParse

    nest_asyncio.apply()
    configure_settings()

    parser = LlamaParse(
        api_key=os.environ.get("LLAMA_CLOUD_API_KEY"),
        result_type="markdown",  # "markdown" and "text" are available
        verbose=True,
    )

    file_extractor = {".pdf": parser}
    documents = SimpleDirectoryReader("./pdf", file_extractor=file_extractor).load_data()

    index = VectorStoreIndex.from_documents(documents)
    index.storage_context.persist(persist_dir="storage")

    query_engine = index.as_query_engine()
    response = query_engine.query("What are the design goals and give details about it please.")
    print(response)


if __name__ == "__main__":
    main()
