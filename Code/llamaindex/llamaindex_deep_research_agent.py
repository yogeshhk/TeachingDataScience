"""A stateful agent workflow: a tool writes into the shared workflow state.

Based on: https://www.youtube.com/watch?v=8a_RMSKJC6A
          https://colab.research.google.com/drive/1xYq4wr4dkmvOuq0Ljwt1W9fIxfR50ekq
Model: local LM Studio server by default (see local_models.py). search_web needs TAVILY_API_KEY (cloud,
optional; not used by main()).
"""
import asyncio
import os

from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.workflow import Context

from local_models import get_llm


async def search_web(query: str) -> str:
    """Useful for using web to answer questions"""
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    return str(await client.search(query))


async def set_name(ctx: Context, name: str) -> str:
    """
    Sets the user's name in the state.
    Args:
        ctx: The context object for accessing state.
        name (str): The name to be set for the user.
    """
    # The workflow state lives in ctx.store (ctx.get and ctx.set were removed).
    state = await ctx.store.get("state", default=None) or {}
    state["name"] = name
    await ctx.store.set("state", state)
    return f"Name set to {name}"


def build_workflow(llm):
    return AgentWorkflow.from_tools_or_functions(
        [set_name],
        llm=llm,
        system_prompt=("You are a helpful assistant that can set a name based on user input. "
                       "When the user tells you their name, use the 'set_name' function."),
        initial_state={"name": "unset"},
        verbose=True,
    )


async def run(workflow, user_msg="My name is Asha"):
    ctx = Context(workflow)
    response = await workflow.run(user_msg=user_msg, ctx=ctx)
    print(f"Workflow response: {response}")
    final_state = await ctx.store.get("state", default=None)
    if final_state and "name" in final_state:
        print(f"Name as stored in final state: {final_state['name']}")
    else:
        print("Name not found in final state.")
    return final_state


def main():
    asyncio.run(run(build_workflow(get_llm())))


if __name__ == "__main__":
    main()
