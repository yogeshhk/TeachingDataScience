"""Conversation memory with LCEL.

The old version used LLMChain + ConversationBufferMemory (removed from langchain 1.x). The current way:
build the chain with LCEL and wrap it in RunnableWithMessageHistory, which loads and saves the
chat history for each session id.
"""
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from local_llm import get_llm

SYSTEM = ("You are a teacher in physics for High School student. Given the text of question, "
          "it is your job to write a answer that question with example.")


def build_chain(llm, store=None):
    """Return a chain that remembers the conversation per session id (store: dict of histories)."""
    store = {} if store is None else store

    def get_history(session_id):
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()
    return RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="question",
        history_messages_key="chat_history",
    )


def main(llm=None):
    chain = build_chain(llm or get_llm())
    config = {"configurable": {"session_id": "demo"}}
    chain.invoke({"question": "What is the formula for Gravitational Potential Energy (GPE)?"}, config=config)
    result = chain.invoke({"question": "What is Joules?"}, config=config)
    print(result)
    return result


if __name__ == "__main__":
    main()
