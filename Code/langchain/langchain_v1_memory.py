"""Memory in an LCEL chain, done by hand with a chat message history.

ConversationBufferMemory now lives only in the langchain_classic compatibility package. The current
building block is a chat message history (langchain_core.chat_history): load it into the prompt, then add
the new turn after each call. See langchain_memory.py for the automatic RunnableWithMessageHistory version.
"""
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough

from local_llm import get_llm


def build_chain(llm, history):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ])
    return (
        RunnablePassthrough.assign(history=lambda x: history.messages)
        | prompt
        | llm
        | StrOutputParser()
    )


def chat(chain, history, user_input):
    response = chain.invoke({"input": user_input})
    # Save the turn (required when wiring memory by hand)
    history.add_user_message(user_input)
    history.add_ai_message(response)
    return response


def main(llm=None):
    history = InMemoryChatMessageHistory()
    chain = build_chain(llm or get_llm(), history)
    print(chat(chain, history, "Hi, I'm Alice"))
    print(chat(chain, history, "What is my name?"))
    return history


if __name__ == "__main__":
    main()
