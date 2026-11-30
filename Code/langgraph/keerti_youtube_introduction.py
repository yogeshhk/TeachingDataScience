"""Screening job applications with a small LangGraph workflow.

Based on: https://www.youtube.com/watch?v=wvNgKx2e_LA

Problem: How to process incoming applications for a Python developer role

START
  -> categorize_experience
    -> assess_skillset
      -> [conditional routing]
        |-> schedule_hr_interview -> END
        |-> escalate_to_recruiter -> END
        |-> reject_application -> END
"""
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from llm_config import get_llm   # the one place to change the model (default: a small local model)


class State(TypedDict):
    application: str
    experience_level: str
    skill_match: str
    response: str


def make_nodes(llm):
    def categorize_experience(state: State) -> State:
        print("\nCategorizing the experience level of candidate : ")
        prompt = ChatPromptTemplate.from_template(
            "Based on the following job application, categorize the candidate as 'Entry-level', 'Mid-level' or 'Senior-level'"
            "Application : {application}"
        )
        experience_level = (prompt | llm).invoke({"application": state["application"]}).content
        print(f"Experience Level : {experience_level}")
        return {"experience_level": experience_level}

    def assess_skillset(state: State) -> State:
        print("\nAssessing the skillset of candidate : ")
        prompt = ChatPromptTemplate.from_template(
            "Based on the job application for a Python Developer, assess the candidate's skillset"
            "Respond with either 'Match' or 'No Match'"
            "Application : {application}"
        )
        skill_match = (prompt | llm).invoke({"application": state["application"]}).content
        print(f"Skill Match : {skill_match}")
        return {"skill_match": skill_match}

    return categorize_experience, assess_skillset


def schedule_hr_interview(state: State) -> State:
    print("\nScheduling the interview : ")
    return {"response": "Candidate has been shortlisted for an HR interview."}


def escalate_to_recruiter(state: State) -> State:
    print("Escalating to recruiter")
    return {"response": "Candidate has senior-level experience but doesn't match job skills."}


def reject_application(state: State) -> State:
    print("Sending rejecting email")
    return {"response": "Candidate doesn't meet JD and has been rejected."}


def route_app(state: State) -> str:
    if state["skill_match"] == "Match":
        return "schedule_hr_interview"
    # If there is a mismatch
    if state["experience_level"] == "Senior-level":
        return "escalate_to_recruiter"
    return "reject_application"


def build_app(llm):
    categorize_experience, assess_skillset = make_nodes(llm)
    workflow = StateGraph(State)
    workflow.add_node("categorize_experience", categorize_experience)
    workflow.add_node("assess_skillset", assess_skillset)
    workflow.add_node("schedule_hr_interview", schedule_hr_interview)
    workflow.add_node("escalate_to_recruiter", escalate_to_recruiter)
    workflow.add_node("reject_application", reject_application)

    workflow.add_edge(START, "categorize_experience")
    workflow.add_edge("categorize_experience", "assess_skillset")
    # after which node the routing happens, and with which function
    workflow.add_conditional_edges("assess_skillset", route_app)
    workflow.add_edge("escalate_to_recruiter", END)
    workflow.add_edge("reject_application", END)
    workflow.add_edge("schedule_hr_interview", END)
    return workflow.compile()


def run_candidate_screening(app, application: str):
    results = app.invoke({"application": application})
    return {
        "experience_level": results["experience_level"],
        "skill_match": results["skill_match"],
        "response": results["response"],
    }


def main(llm=None):
    app = build_app(llm or get_llm())
    print(app.get_graph().draw_ascii())

    application_text = "I have 10 years of experience in software engineering with expertise in JAVA"
    # application_text = "I have 1 year of experience in software engineering with expertise in JAVA"
    # application_text = "I have experience in software engineering with expertise in Python"
    # application_text = "I have 5 years of experience in software engineering with expertise in C++"
    results = run_candidate_screening(app, application_text)
    print("\n\nComputed Results :")
    print(f"Application: {application_text}")
    print(f"Experience Level: {results['experience_level']}")
    print(f"Skill Match: {results['skill_match']}")
    print(f"Response: {results['response']}")
    return results


if __name__ == "__main__":
    main()
