"""Chat engine over an essay: index once, then chat with the index (local models, see local_models.py)."""
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

from local_models import configure_settings


def build_chat_engine(data_dir="./data/paul_graham/", chat_mode="best"):
    llm, _ = configure_settings()
    data = SimpleDirectoryReader(input_dir=data_dir).load_data()
    index = VectorStoreIndex.from_documents(data)
    return index.as_chat_engine(chat_mode=chat_mode, llm=llm, verbose=True)


def main():
    chat_engine = build_chat_engine()
    response = chat_engine.chat("What are the first programs Paul Graham tried writing?")
    print(response)


if __name__ == "__main__":
    main()
