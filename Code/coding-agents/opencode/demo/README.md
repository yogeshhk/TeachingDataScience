# mychatbot (OpenCode demo)

A small chatbot built with OpenCode as the coding agent: a LangChain chain over Groq, a CLI, and a Streamlit page.

- `src/mychatbot/chain.py`: the chat chain; `session.py`: the chat session logic (no UI); `config.py`: settings from
  environment variables (`GROQ_API_KEY`, `mychatbot_MODEL`, `mychatbot_SYSTEM_PROMPT`); `cli.py`: the terminal chat;
  `app.py`: the Streamlit page, which only draws and calls `session.py`.
- `.opencode/`: the agents, commands and skills used to build it; `docs/specs/mychatbot-spec.md`: the spec.

Run (in the `genai` conda env): `streamlit run src/mychatbot/app.py` or `python -m mychatbot.cli` with `src/` on the
path. Tests, offline: `conda run -n genai python -m pytest -q` from this folder.

Hosted Groq model ids retire from time to time; set `mychatbot_MODEL` to a current id from the Groq console.
