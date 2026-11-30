"""Human in the loop: a tool pauses the graph with interrupt() until a person approves the purchase.

The model comes from llm_config.get_llm() (default: a small local model in LM Studio; it must support
tool calling). Cloud alternative: set LLM_PROVIDER=gemini and GEMINI_API_KEY.
"""
from typing import Annotated

from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from llm_config import get_llm


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def get_stock_price(symbol: str) -> float:
    '''Return the current price of a stock given the stock symbol'''
    return {"MSFT": 200.3, "AAPL": 100.4, "AMZN": 150.0, "RIL": 87.6}.get(symbol, 0.0)


@tool
def buy_stocks(symbol: str, quantity: int, total_price: float) -> str:
    '''Buy stocks given the stock symbol and quantity'''
    decision = interrupt(f"Approve buying {quantity} {symbol} stocks for ${total_price:.2f}?")
    if decision == "yes":
        return f"You bought {quantity} shares of {symbol} for a total price of {total_price}"
    return "Buying declined."


TOOLS = [get_stock_price, buy_stocks]


def build_graph(llm):
    llm_with_tools = llm.bind_tools(TOOLS)

    def chatbot_node(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    builder.add_edge("chatbot", END)
    return builder.compile(checkpointer=InMemorySaver())


def main(llm=None, ask=input):
    graph = build_graph(llm or get_llm())
    config = {"configurable": {"thread_id": "buy_thread"}}

    # Step 1: user asks price
    state = graph.invoke({"messages": [{"role": "user", "content": "What is the current price of 10 MSFT stocks?"}]},
                         config=config)
    print(state["messages"][-1].content)

    # Step 2: user asks to buy; the tool pauses the graph
    state = graph.invoke({"messages": [{"role": "user", "content": "Buy 10 MSFT stocks at current price."}]},
                         config=config)
    print(state.get("__interrupt__"))

    # Step 3: resume with the person's decision
    decision = ask("Approve (yes/no): ")
    state = graph.invoke(Command(resume=decision), config=config)
    print(state["messages"][-1].content)
    return state


if __name__ == "__main__":
    main()
