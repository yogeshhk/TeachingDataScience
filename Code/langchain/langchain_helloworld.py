"""Hello world: a prompt, a chat model and an output parser joined with LCEL (prompt | llm | parser)."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from local_llm import get_llm

TEMPLATE = """You are a teacher in physics for High School student. Given the text of question, it is your job to write a answer that question with example.
Question: {text}
Answer:
"""


def build_chain(llm):
    prompt = ChatPromptTemplate.from_template(TEMPLATE)
    return prompt | llm | StrOutputParser()


def main(llm=None):
    chain = build_chain(llm or get_llm(temperature=0.7))
    answer = chain.invoke({"text": "What is the formula for Gravitational Potential Energy (GPE)?"})
    print(answer)
    return answer


if __name__ == "__main__":
    main()
