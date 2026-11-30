"""ADK agent with a single tool: the current stock price from yfinance."""
import yfinance as yf
from google.adk.agents import Agent

from adk_runner import ask_once, gemini_model


def get_stock_price(symbol: str) -> dict:
    """Get current stock price for a given symbol."""
    stock = yf.Ticker(symbol)
    return {"symbol": symbol, "price": stock.info.get("currentPrice")}


agent = Agent(
    name="stock_price_agent",
    model=gemini_model(),
    tools=[get_stock_price],
    instruction="You are a helpful financial assistant. Use tools when needed.",
)

if __name__ == "__main__":
    print(ask_once(agent, "What is NVIDIA's current stock price?"))
