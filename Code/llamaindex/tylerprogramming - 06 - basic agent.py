"""A basic ReAct agent with four arithmetic tools (local model, see local_models.py).

ReActAgent is a workflow agent in current LlamaIndex: construct it directly and await agent.run(...)
(ReActAgent.from_tools and agent.chat were removed). Tracing: see the observability script.
"""
import asyncio

from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import FunctionTool

from local_models import get_llm


def multiply(a: float, b: float) -> float:
    """Multiply two numbers and returns the product"""
    return a * b


def add(a: float, b: float) -> float:
    """Add two numbers and returns the sum"""
    return a + b


def subtract(a: float, b: float) -> float:
    """Subtract two numbers and returns the difference"""
    return a - b


def divide(a: float, b: float) -> float:
    """Divide two numbers and returns the quotient"""
    return a / b


def build_agent(llm):
    tools = [FunctionTool.from_defaults(fn=f) for f in (multiply, add, subtract, divide)]
    return ReActAgent(tools=tools, llm=llm)


async def run(agent, question="What is 20+(2*4) / (5 - 1)? Use a tool to calculate every step."):
    response = await agent.run(user_msg=question)
    print(response)
    return response


def main():
    asyncio.run(run(build_agent(get_llm(temperature=0))))


if __name__ == "__main__":
    main()
