"""Sentiment analysis with a one-word answer: prompt | model | parser."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from local_llm import get_llm

PROMPT = ChatPromptTemplate.from_template(
    "Analyze the sentiment of the following text. "
    "Respond with only one word: Positive, Negative, or Neutral.\n"
    "Text: {input_text}"
)


def build_chain(llm):
    return PROMPT | llm | StrOutputParser()


def main(llm=None):
    chain = build_chain(llm or get_llm(temperature=0))
    sentiment = chain.invoke({"input_text": "I love LangChain! It's the best NLP library I've ever used."})
    print(sentiment)
    return sentiment


if __name__ == "__main__":
    main()
