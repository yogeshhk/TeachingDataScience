"""Streamlit web interface for mychatbot.

This page only draws widgets; the session logic lives in mychatbot.session.
"""

import logging

import streamlit as st

from mychatbot import session
from mychatbot.chain import ChatChainError
from mychatbot.config import get_config

logger = logging.getLogger(__name__)


def init_session_state() -> None:
    """Initialize Streamlit session state."""
    session.init_state(st.session_state)


def get_chain(model_name: str, system_prompt: str):
    """Get or create the chain callable, showing an error if it cannot be built.

    Args:
        model_name: The model to use.
        system_prompt: The system prompt to use.

    Returns:
        The chain callable.
    """
    try:
        return session.get_or_create_chain(st.session_state, model_name, system_prompt)
    except ValueError as e:
        st.error(str(e))
        st.stop()


def handle_user_input(user_input: str, chain) -> None:
    """Show the user's message, then get and show the response.

    Args:
        user_input: The user's message.
        chain: The chain callable.
    """
    session.add_user_message(st.session_state, user_input)

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                st.markdown(session.get_reply(st.session_state, chain))
            except ChatChainError as e:
                st.error(e.user_message)


def clear_conversation() -> None:
    """Clear conversation history."""
    session.clear(st.session_state)


def main() -> None:
    """Main Streamlit app."""
    st.set_page_config(
        page_title="mychatbot",
        layout="centered",
    )

    init_session_state()

    config = get_config()

    with st.sidebar:
        st.header("Settings")

        model_name = st.selectbox(
            "Model",
            options=session.available_models(config.model_name),
            index=0,
        )

        system_prompt = st.text_area(
            "System Prompt",
            value=config.system_prompt,
            height=100,
        )

        if st.button("Clear conversation"):
            clear_conversation()
            st.rerun()

    st.title("mychatbot")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Type your message..."):
        chain = get_chain(model_name, system_prompt)
        handle_user_input(prompt, chain)
        st.rerun()


if __name__ == "__main__":
    main()
