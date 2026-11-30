# https://docs.agno.com
"""Agno agent with a DuckDuckGo web search tool, on a local LM Studio model.

The search itself needs network access; the model runs locally.
"""

from agno.agent import Agent
from agno.tools.duckduckgo import DuckDuckGoTools

from local_model import make_model


def build_agent(model=None):
    """Create the news agent; pass a model to override the LM Studio default."""
    return Agent(
        model=model or make_model(),
        description="You are an enthusiastic news reporter with a flair for storytelling!",
        tools=[DuckDuckGoTools()],  # web search tool
        markdown=True,  # format responses in markdown
    )


if __name__ == "__main__":
    # Agno 2 and later show tool calls in print_response by default (show_tool_calls was removed)
    build_agent().print_response("Tell me about a breaking news story from New York.", stream=True)
