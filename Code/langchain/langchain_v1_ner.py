"""Named-entity extraction with a prompt | model | parser chain."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from local_llm import get_llm

TEMPLATE = """
Identify the named entities (Person, Organization, Amount) in the text.
Format the output as a bulleted list.

Text: {text}
"""


def build_chain(llm):
    return ChatPromptTemplate.from_template(TEMPLATE) | llm | StrOutputParser()


def main(llm=None):
    chain = build_chain(llm or get_llm())
    input_text = "Microsoft is acquiring Nuance Communications for $19.7 billion."
    entities = chain.invoke({"text": input_text})
    print(entities)
    return entities


if __name__ == "__main__":
    main()
