"""Q&A bot over a folder of documents.

Based on "Q&A Bot with GPT-Index and LangChain" (Colab notebook and video):
    https://colab.research.google.com/drive/1JYTczk-4D86XNn0GTaXux5yi2-LfoIPd
    https://www.youtube.com/watch?v=Dhc_fq5iCnU

The original used gpt_index (the old name of LlamaIndex) with GPTSimpleVectorIndex, LLMPredictor and
PromptHelper, which no longer exist. This port uses llama_index.core (VectorStoreIndex + Settings) with a
local model served by LM Studio and a local embedding model; see ../llamaindex/local_models.py for the knobs.

Usage: put .txt or .pdf files in data/book/ and run `python langchain_marcus.py`.
"""
import os

BOOK_DIR = "data/book"
INDEX_DIR = "data/book/index"


def configure(llm=None, embed_model=None):
    """Point LlamaIndex at the local LLM server and a local embedding model."""
    from llama_index.core import Settings

    if llm is None:
        from llama_index.llms.openai_like import OpenAILike

        llm = OpenAILike(
            model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
            api_base=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
            api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
            is_chat_model=True,
            context_window=4096,
            max_tokens=256,
            temperature=0,
        )
    if embed_model is None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.chunk_size = 600
    Settings.chunk_overlap = 20


def construct_index(directory_path=BOOK_DIR, persist_dir=INDEX_DIR):
    from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

    documents = SimpleDirectoryReader(directory_path).load_data()
    book_index = VectorStoreIndex.from_documents(documents)
    book_index.storage_context.persist(persist_dir=persist_dir)
    return book_index


def load_index(persist_dir=INDEX_DIR):
    from llama_index.core import StorageContext, load_index_from_storage

    return load_index_from_storage(StorageContext.from_defaults(persist_dir=persist_dir))


def ask_bot(index):
    query_engine = index.as_query_engine(response_mode="compact")
    while True:
        query = input("What do you want to ask the bot? (exit to quit)\n")
        if query.strip().lower() == "exit":
            break
        response = query_engine.query(query)
        print("\nBot says: \n\n" + str(response) + "\n\n\n")


def main():
    configure()
    index = load_index() if os.path.isdir(INDEX_DIR) else construct_index()
    ask_bot(index)


if __name__ == "__main__":
    main()
