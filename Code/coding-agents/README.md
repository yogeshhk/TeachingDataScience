# Coding agents

Workshop material for AI coding agents that work in a terminal on a real project.

| Folder | Tool | Contents | Tests |
|---|---|---|---|
| [`claudecode/`](claudecode/) | Claude Code | `MyWorkshop/` (a workshop project with its own `CLAUDE.md`), `CadCamWorkshop/` (an STL mesh inspector: core module, CLI and Streamlit page, with its own `CLAUDE.md`), `dot_claude/` (example commands and skills), `MattPocock/` (community resources) | `CadCamWorkshop/tests` (5) |
| [`opencode/`](opencode/) | OpenCode | `demo/` (a LangChain chatbot built with OpenCode: core chain, CLI, Streamlit page, `.opencode/` agents, commands and skills), `opencode.json` | `demo/tests` (118) |

Both tools follow the same ideas: a project instruction file (`CLAUDE.md` or `AGENTS.md`), reusable commands and
skills, sub-agents with a narrow job, and tests the agent runs after each change. Compare the two `demo` projects to
see the same workflow in each tool. The slide decks are `LaTeX/ai_tools_opencode_*.tex` and the Claude Code workshop decks.

Run the tests from each project folder: `conda run -n genai python -m pytest -q`.
