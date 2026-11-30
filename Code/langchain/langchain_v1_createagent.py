"""create_agent and reading the tool output from the message history.

Docs: https://docs.langchain.com/oss/python/langchain/overview
"""
from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langchain.tools import tool

from local_llm import get_llm


@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def build_agent(llm):
    return create_agent(
        model=llm,
        tools=[get_weather],
        system_prompt=("You are a helpful assistant. When you call a tool, its output IS the final answer. "
                       "Do not respond after tool output. Do not explain."),
    )


def main(llm=None):
    agent = build_agent(llm or get_llm())
    response = agent.invoke({"messages": [{"role": "user", "content": "what is the weather in Pune"}]})
    # Intermediate steps are simply the messages: pick the first ToolMessage.
    tool_output = next((m.content for m in response["messages"] if isinstance(m, ToolMessage)), None)
    print(tool_output)
    return tool_output


if __name__ == "__main__":
    main()
