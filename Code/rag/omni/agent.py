"""
LangGraph workflow for Omni-RAG: retrieve, then generate from the retrieved context.

The LLM is any OpenAI-compatible server, by default LM Studio on this machine:
LLM_BASE_URL (default http://localhost:1234/v1), LLM_API_KEY (default lm-studio), LLM_MODEL (default qwen/qwen3-1.7b).
For a cloud server set all three. Nothing heavy happens at import time; call `get_rag_agent()`.
"""
import os
from typing import List, TypedDict

from langgraph.graph import END, StateGraph


def make_llm():
    """Chat model on the configured OpenAI-compatible server."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=0,
        max_tokens=2000,
    )


class AgentState(TypedDict, total=False):
    question: str
    context: List[str]
    answer: str
    retry_count: int


PROMPT = """You are an expert AI assistant. Use the context below to answer the user's question.
If the context contains tables, analyze the rows and columns carefully.

Context:
{context}

Question:
{question}

Answer: /no_think"""
# /no_think: Qwen3 soft switch that skips the thinking mode, which otherwise uses up the token budget.


def strip_think(text: str) -> str:
    """Drop a <think>...</think> block that some local models emit before the answer."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def build_agent(retriever, llm):
    """Compile the retrieve -> generate graph around a retriever and a chat model."""

    def retrieve_node(state: AgentState):
        docs = retriever.invoke(state["question"])
        return {"context": ["\n\n".join(d.page_content for d in docs)]}

    def generate_node(state: AgentState):
        prompt = PROMPT.format(context=state["context"][0], question=state["question"])
        return {"answer": strip_think(llm.invoke(prompt).content)}

    workflow = StateGraph(AgentState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("generate", generate_node)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


def grade_documents(state: AgentState) -> str:
    """Simple relevance check for a self-correction branch: 'empty' when nothing useful came back."""
    if not state.get("context") or len(state["context"][0]) < 10:
        return "empty"
    return "useful"


_AGENT = None


def get_rag_agent():
    """Build (once) the agent over the shared Chroma store from backend.OmniIngestor."""
    global _AGENT
    if _AGENT is None:
        from backend import OmniIngestor

        _AGENT = build_agent(OmniIngestor().get_retriever(), make_llm())
    return _AGENT


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "What does the document say about revenue?"
    print(get_rag_agent().invoke({"question": question, "retry_count": 0})["answer"])
