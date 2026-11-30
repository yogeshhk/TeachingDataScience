"""Prompt templates with RichPromptTemplate (Jinja syntax), for the completion and the chat APIs.

Docs: https://docs.llamaindex.ai/en/stable/use_cases/prompting/
Model: local LM Studio server by default (see local_models.py).
"""
from llama_index.core.prompts import RichPromptTemplate

from local_models import get_llm

TEMPLATE_STR = """We have provided context information below.
---------------------
{{ context_str }}
---------------------
Given this information, please answer the question: {{ query_str }}
"""

QA_TEMPLATE = RichPromptTemplate(TEMPLATE_STR)


def main(llm=None):
    llm = llm or get_llm()
    # A text prompt, for the completion API
    prompt = QA_TEMPLATE.format(context_str="You are an expert in AI", query_str="What are components of AI?")
    response = llm.complete(prompt)
    print(response.text)

    # Or message prompts, for the chat API
    messages = QA_TEMPLATE.format_messages(context_str="You are an expert in AI", query_str="What are components of AI?")
    chat_response = llm.chat(messages)
    print(chat_response.message.content)
    return response.text, chat_response.message.content


if __name__ == "__main__":
    main()
