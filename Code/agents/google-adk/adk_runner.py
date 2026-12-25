"""Small helpers shared by the Google ADK examples.

ADK agents do not answer by themselves: a Runner drives them inside a session. These helpers hide that
boilerplate so each example shows only its agent.

Settings come from environment variables:
- GOOGLE_API_KEY: the Gemini API key (never type it into a file)
- GEMINI_MODEL (default "gemini-3.5-flash-lite"): the Gemini model id
"""
import asyncio
import os

from google.adk.runners import InMemoryRunner
from google.genai import types

DEFAULT_MODEL = "gemini-3.5-flash-lite"
APP_NAME = "adk_examples"


def gemini_model():
    """Return the Gemini model id to use."""
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


class AgentChat:
    """A conversation with one ADK agent; every ask() call stays in the same session."""

    def __init__(self, agent, user_id="user"):
        self.runner = InMemoryRunner(agent=agent, app_name=APP_NAME)
        self.user_id = user_id
        self.session_id = None

    async def ask_async(self, text):
        """Send one user message and return the final text reply."""
        if self.session_id is None:
            session = await self.runner.session_service.create_session(
                app_name=APP_NAME, user_id=self.user_id)
            self.session_id = session.id
        message = types.Content(role="user", parts=[types.Part(text=text)])
        reply = ""
        async for event in self.runner.run_async(
                user_id=self.user_id, session_id=self.session_id, new_message=message):
            if event.is_final_response() and event.content and event.content.parts:
                reply = "".join(part.text or "" for part in event.content.parts)
        return reply

    def ask(self, text):
        """Synchronous wrapper around ask_async, for scripts."""
        return asyncio.run(self.ask_async(text))


def ask_once(agent, text):
    """Run a single question through a fresh session and return the reply."""
    return AgentChat(agent).ask(text)
