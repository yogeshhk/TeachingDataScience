# https://colab.research.google.com/drive/1nEHFgsbl9ZJ97SdIjXZUL8S0TRR3AoFo?usp=sharing
# Original Paper: https://arxiv.org/pdf/2303.17760.pdf
# Website: https://www.camel-ai.org/
# Implementation: https://github.com/camel-ai/camel
"""Streamlit page for the CAMEL role-play. All logic lives in camel_core.py; this page only draws.

Run from this folder:  streamlit run langchain_camel_agent.py
"""
import streamlit as st

import camel_core

st.title("CAMEL Role-Play Agents (LangChain)")
st.sidebar.header("Input Settings")

assistant_role_name = st.sidebar.text_input("Assistant Role Name", "Accountant")
user_role_name = st.sidebar.text_input("User Role Name", "Entrepreneur")
task = st.sidebar.text_area("Task", "Preparing and filing tax returns.")
word_limit = st.sidebar.number_input("Word Limit for Task Brainstorming", value=100, min_value=10)
chat_turn_limit = st.sidebar.number_input("Chat Turn Limit", value=5, min_value=1, max_value=20)

if st.sidebar.button("Start role-play"):
    session = camel_core.CamelRolePlay(assistant_role_name, user_role_name, task, word_limit=int(word_limit))
    with st.spinner("Specifying the task..."):
        st.subheader("Specified task")
        st.write(session.specify_task())

    st.header("Conversation")
    for turn in session.turns(chat_turn_limit=int(chat_turn_limit)):
        st.text(f"AI User ({user_role_name}):")
        st.info(turn.user)
        st.text(f"AI Assistant ({assistant_role_name}):")
        st.success(turn.assistant)
else:
    st.write("Set the roles and the task in the sidebar, then press **Start role-play**.")
