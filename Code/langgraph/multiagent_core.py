"""Core of the tool-using agent demo (no UI import; the Streamlit page is langgraph_multiagent.py).

A ReAct-style agent with three tools: web search, toggle case and sort a string. It is built with
langchain.agents.create_agent, which returns a compiled LangGraph graph (model node <-> tools node).

History: the first version (after a Gemini Pro + Streamlit article and the LangGraph multi-agent
collaboration notebook) wired hub.pull("hwchase17/react"), the old create_react_agent, ToolExecutor and
ToolInvocation by hand inside the Streamlit page. Those APIs are gone; the graph below does the same job.
References:
    https://levelup.gitconnected.com/langgraph-gemini-pro-custom-tool-streamlit-multi-agent-application-development-79c1473086b8
    https://www.youtube.com/watch?v=FWBnNcZv3kw

The model comes from llm_config.get_llm() (default: a small local model in LM Studio).
"""
from dataclasses import dataclass

from langchain_core.tools import StructuredTool

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools when they help: Search for current events, "
    "Toggle_Case to swap upper and lower case, Sort_String to sort the letters of a string."
)


def toggle_case(word: str) -> str:
    """Swap upper case and lower case letters; other characters stay as they are."""
    return word.swapcase()


def sort_string(string: str) -> str:
    """Sort the characters of a string alphabetically."""
    return "".join(sorted(string))


def default_search():
    """DuckDuckGo web search (needs the duckduckgo search package and a network connection)."""
    from langchain_community.tools import DuckDuckGoSearchRun

    return DuckDuckGoSearchRun().run


def build_tools(search=None):
    search = search or default_search()

    def search_fn(query: str) -> str:
        return search(query)

    return [
        StructuredTool.from_function(
            func=search_fn, name="Search",
            description="useful for when you need to answer questions about current events",
        ),
        StructuredTool.from_function(
            func=toggle_case, name="Toggle_Case",
            description="use when you want to convert the letters to uppercase or lowercase",
        ),
        StructuredTool.from_function(
            func=sort_string, name="Sort_String",
            description="use when you want to sort a string alphabetically",
        ),
    ]


@dataclass
class Step:
    """One update from the graph: which node ran and what it produced."""

    node: str
    kind: str      # "ai", "tool" or another message type
    content: str
    tool_calls: list


class MultiAgentApp:
    """Build once, then call run() or stream() with the user's text."""

    def __init__(self, llm=None, search=None, recursion_limit=25):
        if llm is None:
            from llm_config import get_llm

            llm = get_llm()
        from langchain.agents import create_agent

        self.tools = build_tools(search)
        self.recursion_limit = recursion_limit
        self.graph = create_agent(model=llm, tools=self.tools, system_prompt=SYSTEM_PROMPT)

    def _inputs(self, text):
        return {"messages": [("user", text)]}

    def stream(self, text):
        """Yield a Step for every message each node adds."""
        config = {"recursion_limit": self.recursion_limit}
        for update in self.graph.stream(self._inputs(text), config=config, stream_mode="updates"):
            for node, payload in update.items():
                for msg in (payload or {}).get("messages", []):
                    yield Step(node=node, kind=msg.type, content=str(msg.content),
                               tool_calls=list(getattr(msg, "tool_calls", []) or []))

    def run(self, text):
        """Return the final answer text."""
        result = self.graph.invoke(self._inputs(text), config={"recursion_limit": self.recursion_limit})
        return result["messages"][-1].content


if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) or "Sort the letters of the word 'langgraph'."
    for step in MultiAgentApp().stream(question):
        print(f"[{step.node}] {step.kind}: {step.content} {step.tool_calls or ''}")
