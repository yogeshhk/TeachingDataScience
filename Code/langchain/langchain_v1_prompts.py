"""Prompt templates: a plain PromptTemplate and a multi-message ChatPromptTemplate, each in a chain."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

from local_llm import get_llm

TEMPLATE = """You are a {role} assistant.
Task: {task}
Context: {context}
Provide a {format} response."""

TEXT_PROMPT = PromptTemplate(template=TEMPLATE, input_variables=["role", "task", "context", "format"])

CHAT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}"),
    ("human", "{input}"),
    ("ai", "I understand. Let me help with that."),
    ("human", "{follow_up}"),
])


def main(llm=None):
    llm = llm or get_llm()

    # A template can be filled in without a model:
    formatted = TEXT_PROMPT.format(role="helpful", task="explain quantum computing",
                                   context="for beginners", format="simple")
    print(formatted)

    chain = TEXT_PROMPT | llm | StrOutputParser()
    result = chain.invoke({"role": "helpful", "task": "explain quantum computing",
                           "context": "for beginners", "format": "simple"})
    print(result)

    # Chat prompt template
    chain = CHAT_PROMPT | llm | StrOutputParser()
    result2 = chain.invoke({"role": "helpful", "input": "Explain quantum computing",
                            "follow_up": "Make it simpler"})
    print(result2)
    return result, result2


if __name__ == "__main__":
    main()
