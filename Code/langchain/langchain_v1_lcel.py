"""LCEL: one chain, four ways to run it (stream, async invoke, async stream, batch)."""
import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from local_llm import get_llm


def build_chain(llm):
    prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
    # Build chain with pipe operator
    return prompt | llm | StrOutputParser()


async def run_all(chain):
    print("--- 1. Synchronous Streaming ---")
    # Stream tokens as they're generated (Works in standard functions)
    for chunk in chain.stream({"topic": "AI"}):
        print(chunk, end="", flush=True)
    print("\n")

    print("--- 2. Async Invocation ---")
    # Async invocation (Must be inside async function)
    result = await chain.ainvoke({"topic": "AI"})
    print(f"Result: {result}\n")

    print("--- 3. Async Streaming ---")
    async for chunk in chain.astream({"topic": "AI"}):
        print(chunk, end="", flush=True)
    print("\n")

    print("--- 4. Batch Processing ---")
    # Process multiple inputs in parallel (Sync version)
    results = chain.batch([{"topic": "AI"}, {"topic": "ML"}, {"topic": "LangChain"}])
    print(f"Batch Results: {results}")
    return results


def main(llm=None):
    return asyncio.run(run_all(build_chain(llm or get_llm())))


if __name__ == "__main__":
    main()
