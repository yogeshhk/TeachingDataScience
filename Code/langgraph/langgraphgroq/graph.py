"""A one-node LangGraph app for `langgraph dev` (see langgraph.json, which points at `graph`).

The folder name is historical: the default model is now a small local one served by LM Studio.
Environment variables: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL (defaults below).
Groq is an optional alternative (needs GROQ_API_KEY):
    from langchain_groq import ChatGroq
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
"""
import os
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

model = ChatOpenAI(
    base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
    api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
    model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
    temperature=0,
)


class LLMState(TypedDict):
    question: str
    answer: str


def llm_qa(state: LLMState) -> LLMState:
    question = state["question"]
    prompt = f"Answer the following question concisely:\n\n{question}"
    response = model.invoke(prompt)
    return {"question": question, "answer": response.content}


graph = StateGraph(LLMState)
graph.add_node("llm_qa", llm_qa)
graph.add_edge(START, "llm_qa")
graph.add_edge("llm_qa", END)

workflow = graph.compile()


if __name__ == "__main__":
    initial_state: LLMState = {"question": "AI future in India.", "answer": ""}
    result = workflow.invoke(initial_state)
    print("Question:", result["question"])
    print("Answer:", result["answer"])
