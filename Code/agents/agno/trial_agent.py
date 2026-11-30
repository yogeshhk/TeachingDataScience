# https://github.com/agno-agi/agno
"""Minimal single-turn Agno agent on a local LM Studio model."""

from agno.agent import Agent

from local_model import make_model


def build_agent(model=None):
    """Create the agent; pass a model to override the LM Studio default."""
    return Agent(model=model or make_model(), markdown=True)


if __name__ == "__main__":
    build_agent().print_response("what is Python?", stream=True)
