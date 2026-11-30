"""ADK agent whose final answer must match a Pydantic schema (output_schema)."""
import yfinance as yf
from google.adk.agents import Agent
from pydantic import BaseModel, Field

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


class StockAnalysis(BaseModel):
    symbol: str = Field(description="Stock ticker symbol")
    current_price: float = Field(description="Current stock price")
    recommendation: str = Field(description="Buy/Hold/Sell recommendation")
    reasoning: str = Field(description="Analysis reasoning")


agent = Agent(
    name="stock_analyst",
    model=gemini_model(),
    tools=[get_stock_price, get_company_info],
    output_schema=StockAnalysis,
    instruction="Analyze the stock and provide structured recommendation.",
)

if __name__ == "__main__":
    result = StockAnalysis.model_validate_json(ask_once(agent, "Analyze NVIDIA stock"))
    print(f"Symbol: {result.symbol}")
    print(f"Price: ${result.current_price}")
    print(f"Recommendation: {result.recommendation}")
    print(f"Reasoning: {result.reasoning}")
