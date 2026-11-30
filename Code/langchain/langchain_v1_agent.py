"""A tool-calling agent with langchain 1.x create_agent (returns a compiled LangGraph graph)."""
from langchain.agents import create_agent
from langchain_core.tools import tool

from local_llm import get_llm


@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    # Add a print here so you can see when the function actually runs!
    print(f"--- Executing get_weather for {city} ---")
    return f"It's always sunny in {city}!"


def build_agent(llm):
    # create_agent creates a compiled graph that may call the tools.
    return create_agent(
        model=llm,
        tools=[get_weather],
        system_prompt="You are a helpful assistant. If you need weather info, use the tool.",
    )


def main(llm=None):
    agent = build_agent(llm or get_llm())
    inputs = {"messages": [("user", "What is the weather in Pune?")]}
    response = agent.invoke(inputs)
    # The response holds the full message history of the turn; the last message is the
    # assistant's final answer after the tool result.
    for msg in response["messages"]:
        msg.pretty_print()
    return response


if __name__ == "__main__":
    main()
