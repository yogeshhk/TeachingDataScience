"""Minimal ADK agent with one mock tool. The same agent sits in my_agent/ for `adk web` and `adk run`."""
from google.adk.agents import Agent

from adk_runner import ask_once, gemini_model


# Mock tool implementation
def get_current_time(city: str) -> dict:
    """Returns the current time in a specified city."""
    return {"status": "success", "city": city, "time": "10:30 AM"}


root_agent = Agent(
    model=gemini_model(),
    name="root_agent",
    description="Tells the current time in a specified city.",
    instruction="You are a helpful assistant that tells the current time in cities. "
                "Use the 'get_current_time' tool for this purpose.",
    tools=[get_current_time],
)

if __name__ == "__main__":
    print(ask_once(root_agent, "What time is it in Pune?"))
