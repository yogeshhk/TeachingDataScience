# Google ADK (Agent Development Kit) Examples

Minimal agent scripts for [Google's ADK](https://google.github.io/adk-docs/) (package `google-adk`, imported as
`google.adk`; tested with 2.11) on Gemini models. They show single-agent, multi-agent, tool use, structured output
and session management patterns.

## Prerequisites

```bash
conda env create -f environment.yml      # or use the shared genai environment
conda activate google-adk
set GOOGLE_API_KEY=your_gemini_api_key   # environment variable only, never a file in this repo
```

Optional: `GEMINI_MODEL` picks the model (default `gemini-3.5-flash-lite`).

## Files

| File | Description |
|------|-------------|
| `adk_runner.py` | `AgentChat` and `ask_once`: run an agent through an ADK `InMemoryRunner` and session |
| `simple_agent.py` | Minimal agent with a mock time tool (the same agent as `my_agent/`) |
| `single_agent.py` | Agent with a single tool (stock price via yfinance) |
| `agent_with_multipletools.py` | Agent with stock price, company info and analyst recommendation tools |
| `agent_with_structured_output.py` | Final answer must match a Pydantic schema (`output_schema`) |
| `agent_with_session_management.py` | Multi-turn conversation that keeps context in one session |
| `agent_with_google_search_grounding.py` | Grounds answers with the built-in `google_search` tool |
| `multi_agent.py` | A coordinator agent with two `sub_agents` (web and finance) |
| `my_agent/` | Package layout for the ADK tools: `adk web` or `adk run my_agent` from this folder |
| `test_tools.py` | Offline tests: yfinance mocked, agents run on a fake model |

## Running

```bash
python single_agent.py
python multi_agent.py
python -m pytest test_tools.py -q    # no key or network needed
```

## Key Concepts

- `Agent(name, model, instruction, tools)` (alias of `LlmAgent`): the building block; plain Python functions with
  docstrings become tools.
- A `Runner` with a session service drives the agent; `adk_runner.py` wraps this.
- Multi-agent: give an agent `sub_agents=[...]`; the model transfers control by each sub-agent's `description`.
- The earlier versions of these scripts used an imagined `adk` API (`GeminiModel`, `MultiAgentOrchestrator`,
  `agent.run()`) that never existed in the real package; they are now on the real ADK.
