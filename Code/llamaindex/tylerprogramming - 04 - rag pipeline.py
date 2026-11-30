"""A RAG pipeline step by step: load, index into Chroma, retrieve, post-process, synthesize.

Local models by default (see local_models.py). The Chroma database is kept in ./chroma_db.
"""
from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever

from local_models import configure_settings


def build_index(data_dir="./data/paul_graham/", db_path="./chroma_db", collection="quickstart"):
    import chromadb
    from llama_index.vector_stores.chroma import ChromaVectorStore

    # Initialize a client that saves its data to db_path, and a collection in it
    db = chromadb.PersistentClient(path=db_path)
    chroma_collection = db.get_or_create_collection(collection)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    if chroma_collection.count() == 0:
        # First run: load the documents and create the index
        documents = SimpleDirectoryReader(data_dir).load_data()
        return VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    # Later runs: load the index from the stored vectors
    return VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)


def build_query_engine(index, top_k=10, cutoff=0.5):
    retriever = VectorIndexRetriever(index=index, similarity_top_k=top_k)
    response_synthesizer = get_response_synthesizer()
    return RetrieverQueryEngine(
        retriever=retriever,
        response_synthesizer=response_synthesizer,
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=cutoff)],
    )


def main():
    configure_settings()
    query_engine = build_query_engine(build_index())
    response = query_engine.query("What is the meaning of life?")
    print("***********")
    print(response)


if __name__ == "__main__":
    main()
