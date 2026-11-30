# CrewAI Examples

Three standalone [CrewAI](https://github.com/crewAIInc/crewAI) demo crews (tested with CrewAI 1.15), on a local
OpenAI-compatible model server (LM Studio by default):

| File | Crew |
|---|---|
| `crew_job_matching_open_source.py` | Profile analyst, job matcher and career advisor rank job descriptions for a candidate |
| `crew_research_blogging_open_source.py` | Career coach, LinkedIn writer and critic draft a post on rising AI skills |
| `crew_trip_planning_open_source.py` | Destination picker and travel designer write a 7-day island itinerary |
| `crew_common.py` | The shared LLM (`make_llm`) and a DuckDuckGo `web_search` tool |
| `test_crews.py` | Offline tests: every crew runs on a fake LLM |
| `researcher/` | A `crewai create`-style project (YAML agents and tasks); see its own README |

## Model settings

Environment variables, with local defaults:

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

Any OpenAI-compatible server works (Ollama, llama.cpp server, a cloud endpoint): set the three variables.

## Running

```bash
conda activate genai                    # or: conda env create -f environment.yml
python crew_trip_planning_open_source.py
python -m pytest test_crews.py -q       # no server or network needed
```

The search tool needs network access; the model does not leave the machine.

## What changed for CrewAI 1.x

- The LLM is a `crewai.LLM` (model `openai/<id>` plus `base_url`), not a LangChain `OpenAI` object.
- Every `Task` needs an `expected_output`; `verbose` is a boolean; `kickoff()` returns a `CrewOutput` (use `.raw`).
- LangChain's `DuckDuckGoSearchRun` is replaced by a small `@tool` function over the `ddgs` package.
- Each script exposes `build_crew(...)` so tests and other code can reuse the crew.
