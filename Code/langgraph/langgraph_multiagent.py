"""Streamlit page for the tool-using agent. All logic is in multiagent_core.py; this page only draws.

Run:  streamlit run langgraph_multiagent.py
Model: llm_config.get_llm() (default: a small local model in LM Studio).
"""
import streamlit as st

from multiagent_core import MultiAgentApp


@st.cache_resource
def get_app():
    return MultiAgentApp()


def main():
    st.set_page_config(page_title="LangGraph Agent", layout="wide")
    st.title("LangGraph Agent + Custom Tools + Streamlit")
    input_text = st.text_area("Enter your text:")
    if st.button("Run Agent") and input_text.strip():
        for step in get_app().stream(input_text):
            label = f"{step.node} ({step.kind})"
            if step.tool_calls:
                st.write(label, step.tool_calls)
            else:
                st.write(label, step.content)


if __name__ == "__main__":
    main()
