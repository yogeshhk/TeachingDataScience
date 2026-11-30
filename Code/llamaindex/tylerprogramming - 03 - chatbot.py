"""A chatbot loop around a condense-question chat engine (local models, see local_models.py). Type exit to stop."""
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex

from local_models import configure_settings


def build_chat_engine(data_dir="./data/paul_graham/"):
    configure_settings()
    data = SimpleDirectoryReader(input_dir=data_dir).load_data()
    index = VectorStoreIndex.from_documents(data)
    return index.as_chat_engine(chat_mode="condense_question", verbose=True)


def main():
    chat_engine = build_chat_engine()
    # For token streaming use chat_engine.stream_chat(text) and iterate over response.response_gen
    while True:
        text_input = input("User: ")
        if text_input == "exit":
            break
        response = chat_engine.chat(text_input)
        print(f"Agent: {response}")


if __name__ == "__main__":
    main()
