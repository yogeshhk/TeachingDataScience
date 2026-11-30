"""LlamaIndex cookbook: completion, chat, RAG, routing, text-to-SQL, structured output and a ReAct agent.

Adapted from the LlamaIndex "Llama 3 with Groq" cookbook:
    https://docs.llamaindex.ai/en/stable/examples/cookbooks/llama3_cookbook_groq/
The file name is kept for history; the default model is now a small local one served by LM Studio
(see local_models.py). Groq is an optional alternative: set GROQ_API_KEY and use
    from llama_index.llms.groq import Groq; llm = Groq(model="llama-3.1-8b-instant")
(the original llama3-8b-8192 and llama3-70b-8192 ids are retired).

main() runs the ReAct agent. The other recipes are functions you can call one by one.
"""
import asyncio

from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import FunctionTool

from local_models import configure_settings, get_llm

DATA = "data/cookbook"


def basic_calls(llm):
    print(llm.complete("do you like drake or kendrick better?"))
    for t in llm.stream_complete("you're a drake fan. tell me why you like drake more than kendrick"):
        print(t.delta, end="")
    from llama_index.core.llms import ChatMessage

    messages = [
        ChatMessage(role="system", content="You are Kendrick."),
        ChatMessage(role="user", content="Write a verse."),
    ]
    print(llm.chat(messages))


def rag_and_router(llm):
    """Vector search and summary over the two PDFs, then a router that picks one of them."""
    from llama_index.core import SimpleDirectoryReader, SummaryIndex, VectorStoreIndex
    from llama_index.core.query_engine import RouterQueryEngine
    from llama_index.core.tools import QueryEngineTool, ToolMetadata

    docs = SimpleDirectoryReader(input_files=[f"{DATA}/kendrick.pdf", f"{DATA}/drake.pdf"]).load_data()
    index = VectorStoreIndex.from_documents(docs)
    print(index.as_query_engine(similarity_top_k=3).query("Tell me about family matters"))

    summary_index = SummaryIndex.from_documents(docs)
    print(summary_index.as_query_engine().query("Given your assessment of this article, who won the beef?"))

    vector_tool = QueryEngineTool(
        index.as_query_engine(),
        metadata=ToolMetadata(name="vector_search", description="Useful for searching for specific facts."),
    )
    summary_tool = QueryEngineTool(
        index.as_query_engine(response_mode="tree_summarize"),
        metadata=ToolMetadata(name="summary", description="Useful for summarizing an entire document."),
    )
    router = RouterQueryEngine.from_defaults([vector_tool, summary_tool], select_multi=False, verbose=True, llm=llm)
    print(router.query("Tell me about the song meet the grahams - why is it significant"))


def text_to_sql(llm):
    from sqlalchemy import create_engine
    from llama_index.core import SQLDatabase
    from llama_index.core.indices.struct_store import NLSQLTableQueryEngine

    engine = create_engine(f"sqlite:///{DATA}/chinook/chinook.db")
    query_engine = NLSQLTableQueryEngine(
        sql_database=SQLDatabase(engine), tables=["albums", "tracks", "artists"], llm=llm
    )
    response = query_engine.query("What are some tracks from the artist AC/DC? Limit it to 3")
    print(response)
    print(response.metadata["sql_query"])


def structured_output():
    from pydantic import BaseModel
    from llama_index.core.prompts import PromptTemplate

    class Restaurant(BaseModel):
        """A restaurant with name, city, and cuisine."""

        name: str
        city: str
        cuisine: str

    llm = get_llm(pydantic_program_mode="llm")
    prompt_tmpl = PromptTemplate("Generate a restaurant in a given city {city_name}")
    print(llm.structured_predict(Restaurant, prompt_tmpl, city_name="Mumbai"))


def multiply(a: int, b: int) -> int:
    """Multiple two integers and returns the result integer"""
    return a * b


def add(a: int, b: int) -> int:
    """Add two integers and returns the result integer"""
    return a + b


def subtract(a: int, b: int) -> int:
    """Subtract two integers and returns the result integer"""
    return a - b


def divide(a: int, b: int) -> float:
    """Divides two integers and returns the result"""
    return a / b


def build_agent(llm):
    tools = [FunctionTool.from_defaults(fn=f) for f in (multiply, add, subtract, divide)]
    # ReActAgent is a workflow agent now: construct it directly (ReActAgent.from_tools was removed).
    return ReActAgent(tools=tools, llm=llm)


async def run_agent(agent, question="What is (121 + 2) * 5?"):
    response = await agent.run(user_msg=question)
    print(str(response))
    return response


def main():
    llm, _ = configure_settings()
    asyncio.run(run_agent(build_agent(llm)))


if __name__ == "__main__":
    main()
