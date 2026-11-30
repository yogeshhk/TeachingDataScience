"""ADK agent with three yfinance tools: price, company info and analyst recommendations."""
import yfinance as yf
from google.adk.agents import Agent

from adk_runner import ask_once, gemini_model


def get_stock_price(symbol: str) -> float:
    """Get current stock price."""
    return yf.Ticker(symbol).info.get("currentPrice", 0)


def get_company_info(symbol: str) -> dict:
    """Get company information."""
    ticker = yf.Ticker(symbol)
    return {"name": ticker.info.get("longName"),
            "sector": ticker.info.get("sector"),
            "summary": ticker.info.get("longBusinessSummary")}


def get_analyst_recommendations(symbol: str) -> str:
    """Get analyst recommendations."""
    return yf.Ticker(symbol).recommendations.to_string()


agent = Agent(
    name="financial_analyst",
    model=gemini_model(),
    tools=[get_stock_price, get_company_info, get_analyst_recommendations],
    instruction="Provide detailed financial analysis using available tools.",
)

if __name__ == "__main__":
    print(ask_once(agent, "Write a report on NVIDIA stock"))
