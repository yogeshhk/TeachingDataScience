"""
Resume RAG with LlamaIndex: semantic chunking, a vector index (FAISS when it imports, else in-memory) and an
OpenAI-compatible LLM, by default LM Studio on this machine (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL; see llm_parsing.py).

    python llm_llamaindex_rag.py          # indexes the fictitious resumes in data/ and asks two questions
"""
import os

from llama_index.core import Settings, SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SemanticSplitterNodeParser

from llm_parsing import llm_settings

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384  # dimension of BAAI/bge-small-en-v1.5


def make_llm():
    """LlamaIndex LLM for any OpenAI-compatible server (LM Studio by default)."""
    from llama_index.llms.openai_like import OpenAILike

    base_url, api_key, model = llm_settings()
    return OpenAILike(model=model, api_base=base_url, api_key=api_key, is_chat_model=True,
                      context_window=8192, timeout=120)


def make_vector_store():
    """FAISS store when faiss imports cleanly, else None (LlamaIndex then keeps vectors in memory)."""
    try:
        import faiss
        from llama_index.vector_stores.faiss import FaissVectorStore
    except Exception:
        return None
    return FaissVectorStore(faiss_index=faiss.IndexFlatL2(EMBED_DIM))


class ResumeRAG:
    """Builds an index over the resumes in a folder and answers questions about them."""

    def __init__(self, data_dir: str = "data", llm=None, embed_model=None):
        self.data_dir = data_dir
        self.llm = llm or make_llm()
        if embed_model is None:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
        self.embed_model = embed_model
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model
        self.index = self._build_index()

    def _build_index(self):
        if not os.path.exists(self.data_dir):
            print(f"Data directory '{self.data_dir}' not found. Please create it and add resumes.")
            return None
        documents = SimpleDirectoryReader(self.data_dir).load_data()
        if not documents:
            print("No documents found in the data directory.")
            return None
        splitter = SemanticSplitterNodeParser(
            buffer_size=1, breakpoint_percentile_threshold=95, embed_model=self.embed_model
        )
        nodes = splitter.get_nodes_from_documents(documents)
        vector_store = make_vector_store()
        if vector_store is None:
            return VectorStoreIndex(nodes)
        return VectorStoreIndex(nodes, storage_context=StorageContext.from_defaults(vector_store=vector_store))

    def query(self, question: str):
        if not self.index:
            return "The index has not been built. Please add resumes to the data folder and restart."
        return self.index.as_query_engine().query(question)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    rag_system = ResumeRAG(data_dir=os.path.join(here, "data"))
    if rag_system.index:
        for question in ["Who has experience with machine learning?", "List the skills of each candidate."]:
            print(f"Q: {question}")
            print(f"A: {rag_system.query(question)}\n")
