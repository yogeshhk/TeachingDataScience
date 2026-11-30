"""ADK agent grounded with the built-in Google Search tool (Gemini models only)."""
from google.adk.agents import Agent
from google.adk.tools import google_search

from adk_runner import ask_once, gemini_model

agent = Agent(
    name="search_agent",
    model=gemini_model(),
    tools=[google_search],
    instruction="Provide well-researched answers with citations.",
)

if __name__ == "__main__":
    # The reply is grounded in Google Search results
    print(ask_once(agent, "What are the latest developments in AI semiconductor technology?"))
