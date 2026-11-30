# Ref video CrewAI Tutorial - Next Generation AI Agent Teams (Fully Local) Matthew Berman
# https://www.youtube.com/watch?v=tnejrr-0a94
# https://github.com/crewAIInc/crewAI
"""A three-agent crew (career coach, LinkedIn writer, critic) that drafts a post on rising AI skills.

Runs on a local OpenAI-compatible server (LM Studio by default); see crew_common.py for the settings.
"""
from crewai import Agent, Crew, Process, Task

from crew_common import make_llm, web_search


def build_crew(llm=None, tools=None):
    """Assemble the crew; pass llm or tools to override the local defaults (tests pass fakes)."""
    llm = llm or make_llm()
    tools = [web_search] if tools is None else tools

    coach = Agent(
        role="Senior Career Coach",
        goal="Find and explore the most exciting career skills related to tech and AI in {year}",
        backstory="You are an expert career coach who knows how to spot emerging trends and skills "
                  "needed in AI and tech.",
        verbose=True,
        allow_delegation=False,
        tools=tools,
        llm=llm,
    )
    influencer = Agent(
        role="LinkedIn Influencer Writer",
        goal="Write an engaging and interesting LinkedIn post in at most 200 words.",
        backstory="You are an expert writer on LinkedIn in the field of AI and tech.",
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )
    critic = Agent(
        role="Expert Writing Critic",
        goal="Provide feedback on post drafts and improve them.",
        backstory="You are an expert at giving feedback to technical writers. Make sure the suggestions "
                  "are actionable, compelling, simple and concise, and that the post is within 200 words "
                  "with relevant hashtags.",
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    task_search = Task(
        description="Make a detailed report on the latest rising skills in the AI and tech space in {year}.",
        expected_output="A bullet list of at least 5 exciting new AI and tech skills, one line each.",
        agent=coach,
    )
    task_post = Task(
        description="Write a LinkedIn post with a short but impactful headline and at most 200 words. "
                    "It should list the latest AI and tech skills that are going to be in demand.",
        expected_output="A LinkedIn post: headline plus body, at most 200 words.",
        agent=influencer,
        context=[task_search],
    )
    task_critique = Task(
        description="Identify parts of the post that are not concise enough and improve them. Make sure "
                    "the post has an engaging headline of at most 30 characters and at most 200 words.",
        expected_output="The final, improved LinkedIn post.",
        agent=critic,
        context=[task_post],
    )

    # Sequential process: tasks run one after the other, each output feeds the next task as context
    return Crew(
        agents=[coach, influencer, critic],
        tasks=[task_search, task_post, task_critique],
        process=Process.sequential,
        verbose=True,
    )


if __name__ == "__main__":
    from datetime import date

    result = build_crew().kickoff(inputs={"year": str(date.today().year)})
    print("######################")
    print(result.raw)
