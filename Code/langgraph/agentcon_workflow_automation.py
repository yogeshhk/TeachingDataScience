"""Email workflow (AgentCon demo): read, classify as spam or not, then handle spam or draft a reply.

The model comes from llm_config.get_llm() (default: a small local model in LM Studio).
"""
import os
from typing import Dict, List

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from llm_config import get_llm   # the one place to change the model


class EmailState(BaseModel):
    email_content: str = ""
    is_spam: bool = False
    category: str = ""
    draft_response: str = ""
    messages: List[Dict[str, str]] = []


def read_email(state: EmailState) -> EmailState:
    return state


def make_classify_email(llm):
    def classify_email(state: EmailState) -> EmailState:
        prompt = (f"Classify this email as spam or legitimate:\n{state.email_content}\n"
                  "Respond with only 'spam' or 'legitimate'.")
        response = llm.invoke(prompt)
        is_spam = "spam" in response.content.lower()
        return state.model_copy(update={
            "is_spam": is_spam,
            "messages": state.messages + [{"role": "classifier", "content": response.content}],
        })
    return classify_email


def handle_spam(state: EmailState) -> EmailState:
    return state.model_copy(update={
        "messages": state.messages + [{"role": "system", "content": "Email marked as spam"}],
    })


def make_draft_response(llm):
    def draft_response(state: EmailState) -> EmailState:
        response = llm.invoke(f"Draft a professional response to:\n{state.email_content}")
        return state.model_copy(update={
            "draft_response": response.content,
            "messages": state.messages + [{"role": "drafter", "content": response.content}],
        })
    return draft_response


def route_email(state: EmailState) -> str:
    """Conditional routing based on classification: return the exact node name."""
    return "spam_handler" if state.is_spam else "response_drafter"


def build_app(llm):
    workflow = StateGraph(EmailState)
    workflow.add_node("read_email", read_email)
    workflow.add_node("classify_email", make_classify_email(llm))
    workflow.add_node("spam_handler", handle_spam)
    workflow.add_node("response_drafter", make_draft_response(llm))

    workflow.add_edge(START, "read_email")
    workflow.add_edge("read_email", "classify_email")
    workflow.add_conditional_edges("classify_email", route_email)
    workflow.add_edge("spam_handler", END)
    workflow.add_edge("response_drafter", END)
    return workflow.compile()


def save_graph_png(app, path="langgraph_email_workflow_graph.png"):
    """Render the graph (draw_mermaid_png calls the mermaid.ink web service)."""
    with open(path, "wb") as f:
        f.write(app.get_graph().draw_mermaid_png())
    print(f"Graph saved as '{path}' in {os.getcwd()}")


def main(llm=None, save_png=False):
    app = build_app(llm or get_llm())
    if save_png:
        save_graph_png(app)
    print(app.get_graph().draw_ascii())

    result = app.invoke(EmailState(email_content="Hello, I'd like to schedule a meeting to discuss the project timeline."))
    print(f"Is Spam: {result['is_spam']}")
    print(f"Draft Response: {result['draft_response']}")

    spam_result = app.invoke(EmailState(email_content="URGENT! You've won $1M! Click here now!!!"))
    print(f"Is Spam: {spam_result['is_spam']}")
    return result, spam_result


if __name__ == "__main__":
    main()
