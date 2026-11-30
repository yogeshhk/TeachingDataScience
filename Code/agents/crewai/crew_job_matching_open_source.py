# Pattern adapted from https://github.com/crewAIInc/crewAI-examples (trip_planner)
"""A three-agent crew that matches a candidate profile to job descriptions.

The earlier version of this script was a half-renamed copy of the trip planner (it imported a missing
tools package and a missing TripTasks class), so it never ran; this version does the job its name says.
Runs on a local OpenAI-compatible server (LM Studio by default); see crew_common.py for the settings.
"""
from textwrap import dedent

from crewai import Agent, Crew, Process, Task

from crew_common import make_llm


def build_crew(llm=None):
    """Assemble the crew; inputs education, experience, skills and job_descriptions are given at kickoff."""
    llm = llm or make_llm()

    profile_analyst = Agent(
        role="Candidate Profile Analyst",
        goal="Summarise a candidate's strengths and gaps from their education, experience and skills",
        backstory="A recruiter who has read thousands of CVs and spots transferable skills quickly.",
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )
    job_matcher = Agent(
        role="Job Matching Specialist",
        goal="Rank job descriptions by how well they fit a candidate profile",
        backstory="A hiring consultant who compares role requirements with candidate profiles, point by point.",
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )
    career_advisor = Agent(
        role="Career Advisor",
        goal="Turn a job ranking into clear, practical next steps for the candidate",
        backstory="A mentor who helps people close skill gaps and prepare strong applications.",
        allow_delegation=False,
        verbose=True,
        llm=llm,
    )

    profile_task = Task(
        description=dedent("""\
            Analyse this candidate.
            Education: {education}
            Experience: {experience}
            Skills: {skills}"""),
        expected_output="A short profile: key strengths, notable gaps and the kinds of roles that suit.",
        agent=profile_analyst,
    )
    match_task = Task(
        description=dedent("""\
            Using the candidate profile, rank these job descriptions from best to worst fit:
            {job_descriptions}"""),
        expected_output="A ranked list of the jobs, each with a fit score out of 10 and a one-line reason.",
        agent=job_matcher,
        context=[profile_task],
    )
    advice_task = Task(
        description="Advise the candidate on the top-ranked job: skills to build, and how to present "
                    "their experience in the application.",
        expected_output="A markdown action plan with at most 5 steps.",
        agent=career_advisor,
        context=[profile_task, match_task],
    )

    return Crew(
        agents=[profile_analyst, job_matcher, career_advisor],
        tasks=[profile_task, match_task, advice_task],
        process=Process.sequential,
        verbose=True,
    )


if __name__ == "__main__":
    print("## Welcome to the Job Matching Crew")
    print("-----------------------------------")
    inputs = {
        "education": input("Your education: "),
        "experience": input("Your work experience: "),
        "skills": input("Your key skills: "),
        "job_descriptions": input("Job descriptions to compare (separate them with ';'): "),
    }
    result = build_crew().kickoff(inputs=inputs)
    print("\n\n########################")
    print("## Your job match plan")
    print("########################\n")
    print(result.raw)
