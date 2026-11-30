# Agno Agent Examples

Minimal agent scripts for the [Agno](https://github.com/agno-agi/agno) framework (tested with Agno 3.2), backed
by a local LLM server.

## Prerequisites

- **LM Studio** serving its OpenAI-compatible API (default `http://localhost:1234/v1`)
- A model loaded in LM Studio (default `qwen/qwen3-1.7b`)

The model settings are environment variables, read in `local_model.py`:

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

## Files

| File | Description |
|------|-------------|
| `local_model.py` | Builds the `LMStudio` model from the environment variables above |
| `trial_agent.py` | Minimal single-turn agent |
| `reasoning_agent.py` | Agent that streams step-by-step reasoning (`ReasoningTools`, `YFinanceTools`; needs network for prices) |
| `web_search_agent.py` | Agent with the DuckDuckGo search tool (needs network for search) |
| `rag_agent.py` | Stub: placeholder for a future RAG-over-documents example |
| `test_agno.py` | Offline tests: the LM Studio server is mocked |

Each script exposes `build_agent(model=None)`, so a test or another script can pass a different model.

## Quick Start

```bash
conda activate genai        # Agno runs in the shared genai environment
python trial_agent.py
python -m pytest test_agno.py -q
```

## Notes

- Agno 2 removed `show_tool_calls` (tool calls now show by default) and renamed `stream_intermediate_steps` to
  `stream_events`; `YFinanceTools` flags gained an `enable_` prefix. The scripts use the current names.
- No cloud key is needed; the model runs locally.
