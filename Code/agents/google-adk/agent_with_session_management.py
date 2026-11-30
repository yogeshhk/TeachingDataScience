"""ADK agent that remembers earlier turns: every question goes into the same in-memory session."""
import yfinance as yf
from google.adk.agents import Agent

from adk_runner import AgentChat, gemini_model


def get_stock_price(symbol: str) -> float:
    """Get current stock price."""
    return yf.Ticker(symbol).info.get("currentPrice", 0)


def get_company_info(symbol: str) -> dict:
    """Get company information."""
    ticker = yf.Ticker(symbol)
    return {"name": ticker.info.get("longName"),
            "sector": ticker.info.get("sector"),
            "summary": ticker.info.get("longBusinessSummary")}


agent = Agent(
    name="financial_advisor",
    model=gemini_model(),
    tools=[get_stock_price, get_company_info],
    instruction="You are a financial advisor. Remember previous conversations.",
)

if __name__ == "__main__":
    # AgentChat keeps one session (InMemorySessionService) for all turns
    chat = AgentChat(agent, user_id="user-123")
    print(chat.ask("What's NVIDIA's stock price?"))
    print(chat.ask("How about their competitor AMD?"))  # the agent remembers the earlier turn
    print(chat.ask("Compare both companies"))
