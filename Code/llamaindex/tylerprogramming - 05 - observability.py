"""Observability: trace every LlamaIndex step, and persist the index so later runs load it from storage.

Tracing is optional. The simple handler prints each LLM call to the console and needs nothing extra.
For Arize Phoenix (hosted at llamatrace.com) set PHOENIX_API_KEY and install
llama-index-callbacks-arize-phoenix; that is a cloud service, so it is off by default.
Docs: https://docs.llamaindex.ai/en/stable/module_guides/observability/
"""
import os

import llama_index.core
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, load_index_from_storage

from local_models import configure_settings


def enable_tracing():
    if os.getenv("PHOENIX_API_KEY"):
        os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"api_key={os.environ['PHOENIX_API_KEY']}"
        llama_index.core.set_global_handler("arize_phoenix", endpoint="https://llamatrace.com/v1/traces")
        return "arize_phoenix"
    llama_index.core.set_global_handler("simple")
    return "simple"


def load_or_build(pdf_dir="pdf/", persist_dir="storage"):
    if os.path.exists(persist_dir):
        print("Loading index from storage")
        return load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))
    print("Creating new index")
    index = VectorStoreIndex.from_documents(SimpleDirectoryReader(pdf_dir).load_data())
    index.storage_context.persist(persist_dir=persist_dir)
    return index


def main():
    enable_tracing()
    configure_settings()
    query_engine = load_or_build().as_query_engine()
    print(query_engine.query("What are the design goals and give details about it please."))


if __name__ == "__main__":
    main()
