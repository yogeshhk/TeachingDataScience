"""
LangGraph agent configuration and setup.
"""
import os
from typing import List
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver


# System prompt for the document intelligence assistant
SYSTEM_PROMPT = """You are a helpful document intelligence assistant. You have access to documents that have been uploaded and processed (PDFs, Word documents, presentations, HTML files, etc.).

GUIDELINES:
- Use the search_documents tool to find relevant information
- Be efficient: one well-crafted search is usually sufficient
- Only search again if the first results are clearly incomplete
- Provide clear, accurate answers based on the document contents
- Always cite your sources with filenames or document titles
- If information isn't found, say so clearly
- Be concise but thorough

When answering:
1. Search the documents with a focused query
2. Synthesize a clear answer from the results
3. Include source citations (filenames)
4. Only search again if absolutely necessary
"""


def create_documentation_agent(tools: List[BaseTool], model_name: str = None):
    """
    Create a document intelligence assistant agent using LangGraph.

    Args:
        tools: List of tools the agent can use
        model_name: chat model id; default LLM_MODEL (qwen/qwen3-1.7b). The server is LLM_BASE_URL
            (default LM Studio, http://localhost:1234/v1) with key LLM_API_KEY; the model must support tool calls.

    Returns:
        A configured LangGraph agent
    """
    # Initialize the language model on an OpenAI-compatible server (LM Studio by default)
    llm = ChatOpenAI(
        base_url=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
        api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
        model=model_name or os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
        temperature=0,
    )

    # Create a memory saver for conversation history
    memory = MemorySaver()

    # Create the ReAct agent
    agent = create_react_agent(
        llm,
        tools=tools,
        prompt=SYSTEM_PROMPT,
        checkpointer=memory
    )

    return agent
