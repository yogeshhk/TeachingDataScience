"""ADK multi-agent team: a coordinator that hands work to a web agent and a finance agent.

ADK has no separate orchestrator class: the coordinator is an ordinary agent with sub_agents, and the model
transfers control to the sub-agent whose description fits the request.
"""
from google.adk.agents import Agent

from adk_runner import ask_once, gemini_model


def web_search(query: str) -> str:
    """Search the web for information."""
    # Stub: replace with a real search API, or use google.adk.tools.google_search
    return f"Web search results for: {query}"


def get_stock_data(symbol: str) -> dict:
    """Get comprehensive stock data."""
    import yfinance as yf
    ticker = yf.Ticker(symbol)
    return {
        "price": ticker.info.get("currentPrice"),
        "recommendations": ticker.recommendations.tail(5).to_dict(),
    }


web_agent = Agent(
    name="web_agent",
    model=gemini_model(),
    description="Finds market news and trends on the web.",
    tools=[web_search],
    instruction="Search the web and provide sourced information.",
)

finance_agent = Agent(
    name="finance_agent",
    model=gemini_model(),
    description="Fetches stock data and analyses it.",
    tools=[get_stock_data],
    instruction="Analyze financial data and present in clear tables.",
)

coordinator = Agent(
    name="coordinator",
    model=gemini_model(),
    instruction="""You coordinate a team of specialized agents.
    - Use web_agent for market news and trends
    - Use finance_agent for stock data and analysis
    - Synthesize their outputs into comprehensive reports.""",
    sub_agents=[web_agent, finance_agent],
)

if __name__ == "__main__":
    print(ask_once(
        coordinator,
        "Provide a comprehensive analysis of AI semiconductor companies "
        "including market outlook and financial performance"))
