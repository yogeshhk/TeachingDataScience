# Ref video CrewAI Tutorial - Next Generation AI Agent Teams (Fully Local) Matthew Berman
# https://www.youtube.com/watch?v=tnejrr-0a94
# https://github.com/crewAIInc/crewAI
"""A two-agent crew that picks a beach island destination and writes a 7-day itinerary.

Runs on a local OpenAI-compatible server (LM Studio by default); see crew_common.py for the settings.
"""
from crewai import Agent, Crew, Process, Task

from crew_common import make_llm, web_search


def build_crew(llm=None, tools=None):
    """Assemble the crew; pass llm or tools to override the local defaults (tests pass fakes)."""
    llm = llm or make_llm()
    tools = [web_search] if tools is None else tools

    city_selection_agent = Agent(
        role="Tourist City Selection Expert",
        goal="Select the best islands based on the destinations where Indians can go",
        backstory="An expert in picking ideal destinations who is aware of the latest geopolitical situation.",
        verbose=True,
        allow_delegation=False,
        tools=tools,
        llm=llm,
    )
    travel_planning_agent = Agent(
        role="Amazing Travel Package Designer",
        goal="Create the most amazing travel itineraries with budget and packing suggestions for the destination",
        backstory="Specialist in travel planning and logistics with decades of experience.",
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    task1 = Task(
        description="Identify favourable tourist islands with beaches that are friendly to Indian travellers. "
                    "They can be domestic, within Indian territory, or in the Indian Ocean.",
        expected_output="A short list of islands with one line each on why it suits, and the single best pick.",
        agent=city_selection_agent,
    )
    task2 = Task(
        description="""Expand this guide into a full 7-day travel itinerary for the selected destination,
        with detailed per-day plans, including weather forecasts, places to eat, packing suggestions
        and a budget breakdown.

        You MUST suggest actual places to visit, actual hotels to stay and actual restaurants to go to.

        This itinerary should cover all aspects of the trip, from arrival to departure, integrating the
        city guide information with practical travel logistics. Be specific and give a reason why you
        picked each place and what makes it special.""",
        expected_output="A complete travel plan in markdown: daily schedule, expected weather, clothing and "
                        "items to pack, and a detailed budget.",
        agent=travel_planning_agent,
        context=[task1],
    )

    return Crew(
        agents=[city_selection_agent, travel_planning_agent],
        tasks=[task1, task2],
        process=Process.sequential,
        verbose=True,
    )


if __name__ == "__main__":
    result = build_crew().kickoff()
    print("######################")
    print(result.raw)
