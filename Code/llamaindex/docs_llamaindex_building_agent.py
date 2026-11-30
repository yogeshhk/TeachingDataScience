"""A function-calling agent with two math tools.

Docs: https://docs.llamaindex.ai/en/stable/understanding/agent/
Model: local LM Studio server by default (see local_models.py).
"""
import asyncio

from llama_index.core.agent.workflow import FunctionAgent

from local_models import get_llm


def multiply(a: float, b: float) -> float:
    """Multiply two numbers and returns the product"""
    return a * b


def add(a: float, b: float) -> float:
    """Add two numbers and returns the sum"""
    return a + b


def build_agent(llm):
    return FunctionAgent(
        tools=[multiply, add],
        llm=llm,
        system_prompt="You are an agent that can perform basic mathematical operations using tools.",
    )


async def run(agent, question="What is 20+(2*4)?"):
    response = await agent.run(user_msg=question)
    print(response)
    return response


def main():
    asyncio.run(run(build_agent(get_llm())))


if __name__ == "__main__":
    main()
