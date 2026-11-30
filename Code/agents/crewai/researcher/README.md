# Researcher Crew

A multi-agent [CrewAI](https://crewai.com) project in the `crewai create` layout. Dependencies are declared in
`pyproject.toml` (Python >=3.10, <3.14; `crewai[tools]` 1.15 or later); `crewai install` resolves them.

The agents use a local OpenAI-compatible model server (LM Studio by default), set by environment variables:
`LLM_BASE_URL` (default `http://localhost:1234/v1`), `LLM_API_KEY` (default `lm-studio`) and `LLM_MODEL` (default
`qwen/qwen3-1.7b`); see `make_llm()` in `src/researcher/crew.py`. A `MODEL` entry in a local `.env` file is no longer
read by the agents. Never put a key in a file in this repo.

Run from this folder:

```bash
crewai run
```

Unmodified, it writes a `report.md` with research on LLMs. The offline test for this project is in
`../test_crews.py` (`TestResearcherProject`).

To customise: `src/researcher/config/agents.yaml` (agents), `src/researcher/config/tasks.yaml` (tasks),
`src/researcher/crew.py` (logic, model and tools), `src/researcher/main.py` (inputs).
