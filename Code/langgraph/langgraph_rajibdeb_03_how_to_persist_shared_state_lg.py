# Author: Rajib Deb
# A simple example showing how langgraph persists state
#
# Updated for LangGraph 1.x: the original subclassed the old BaseCheckpointSaver (get/put) to store
# pickled checkpoints in SQLite through a helper module, and used MessageGraph. Both APIs changed.
# Now a checkpointer is passed to compile() and every thread_id keeps its own conversation:
#   * InMemorySaver (default here): state lives as long as the process.
#   * SqliteSaver: state survives restarts. Needs the langgraph-checkpoint-sqlite package:
#         from langgraph.checkpoint.sqlite import SqliteSaver
#         with SqliteSaver.from_conn_string("checkpoints.sqlite") as saver: app = build_app(llm, saver)
# The model comes from llm_config.get_llm() (default: a small local model in LM Studio).
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from llm_config import get_llm


def build_app(llm, checkpointer=None):
    def personal_assistant(state: MessagesState):
        # We return a list, because this will get added to the existing list
        return {"messages": [llm.invoke(state["messages"])]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("assistant", personal_assistant)
    workflow.add_edge(START, "assistant")
    workflow.add_edge("assistant", END)
    return workflow.compile(checkpointer=checkpointer or InMemorySaver())


def ask(app, content, session_id="2"):
    response = app.invoke({"messages": [HumanMessage(content=content)]},
                          {"configurable": {"thread_id": session_id}})
    return response["messages"][-1].content


def main(llm=None):
    app = build_app(llm or get_llm())
    while True:
        content = input("Ask me a question (exit to quit)\n")
        if content == "exit":
            break
        print(ask(app, content))


if __name__ == "__main__":
    main()
