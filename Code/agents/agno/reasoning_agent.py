# https://github.com/agno-agi/agno
"""Agno agent that shows its step-by-step reasoning while it writes a stock report.

Needs network access for the yfinance data; the model itself is local (LM Studio).
"""

from agno.agent import Agent
from agno.tools.reasoning import ReasoningTools
from agno.tools.yfinance import YFinanceTools

from local_model import make_model


def build_agent(model=None):
    """Create the reasoning agent; pass a model to override the LM Studio default."""
    return Agent(
        model=model or make_model(),
        tools=[
            ReasoningTools(add_instructions=True),
            YFinanceTools(
                enable_stock_price=True,
                enable_analyst_recommendations=True,
                enable_company_info=True,
                enable_company_news=True,
            ),
        ],
        instructions=[
            "Use tables to display data",
            "Only output the report, no other text",
        ],
        markdown=True,
    )


if __name__ == "__main__":
    build_agent().print_response(
        "Write a report on NVDA",
        stream=True,
        show_full_reasoning=True,
        stream_events=True,  # was stream_intermediate_steps before Agno 2
    )
