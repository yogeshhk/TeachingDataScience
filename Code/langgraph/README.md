# LangGraph Examples

LangGraph code samples covering the core concepts of stateful, graph-based agent orchestration.

## Setup
```bash
conda env create -f environment.yml
conda activate langgraph
```
The author's shared conda env is `genai`; `environment.yml` is for a fresh machine. Every script runs with a
local model and no key by default (see `llm_config.py` below). Cloud keys (`GROQ_API_KEY`, `GEMINI_API_KEY`) are
needed only for the optional cloud providers and are read from the environment; there is no `.env.example`.

## Tests
Offline (fake models, the network is blocked in `conftest.py`), from this folder:
```bash
conda run -n genai python -m pytest -q
```

## Contents

### Root-level files (CodeBasics series)
Step-by-step progression from simple graphs to production agent patterns:

| File | Concept |
|------|---------|
| `codebasics_1_simple_graph.ipynb` | Graph definition, nodes, edges |
| `codebasics_2_graph_with_condition.ipynb` | Conditional routing |
| `codebasics_3_chatbot.ipynb` | Stateful chatbot with memory |
| `codebasics_4_tool_call.ipynb` | Integrating tools |
| `codebasics_5_tool_call_agent.ipynb` | Full ReAct agent |
| `codebasics_6_memory.ipynb` | Persistent memory across turns |
| `codebasics_7_langsmith_tracing.ipynb` | Observability with LangSmith |
| `codebasics_8_HITL.py` | Human-in-the-loop interrupts |
| `jamesbriggs_01_gpt_4o_research_agent.ipynb` | Research agent on an OpenAI model |
| `agentcon_workflow_automation.py` | AgentCon workflow demo |
| `keerti_youtube_introduction.py` | Introductory graph script |

### One place to choose the model, and a ReAct agent from scratch
| File | Concept |
|------|---------|
| `llm_config.py` | The single place to choose the chat model for the seminar examples (`MODEL_NAME`, or the `LLM_MODEL` environment variable). Default: a small local model in LM Studio, no key and no per-token charge. `python llm_config.py` lists the model ids your server offers |
| `react_demo/react_agent.py` | ReAct loop (llm node, tool node, router); the model comes from `llm_config.py`, with `--provider` and `--model` switches |
| `react_demo/text_react_agent.py` | ReAct with a plain-text protocol (`Action:` / `Action Input:` / `Observation:` / `Final Answer:`), no `bind_tools`, for small models that ignore tool schemas |
| `react_demo/workflow_compare.py` | A fixed workflow, not an agent: fetch two cities, compare in code, phrase with the model |
| `workflow_demo/email_triage.py` | Email triage workflow: four nodes, a state with a log reducer, one conditional edge. `python workflow_demo/email_triage.py --email "..."` |
| `test_llm_config.py`, `test_langgraph_scripts.py`, `test_multiagent_core.py`, `react_demo/test_*.py`, `workflow_demo/test_email_triage.py` | Mocked tests, no network or keys (one `pytest` run from this folder covers them all) |

Providers: `lmstudio` (default), `ollama`, `groq`, `gemini`. Default setup: load a small model such as
`gemma-2-2b-it` (Q4_K_M, about 1.7 GB) in LM Studio, start its local server, run `python llm_config.py`
and set `MODEL_NAME` to the id it prints (or set `LLM_MODEL`, for example `qwen/qwen3-1.7b`). The root-level
scripts (`agentcon_...`, `codebasics_8_HITL.py`, `keerti_...`, `langgraph_rajibdeb_03_...`, `multiagent_core.py`)
take their model from `llm_config.py`; `langgraphgroq/graph.py` reads `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`
directly (default LM Studio, `qwen/qwen3-1.7b`). The codebasics notebooks keep their own models. Each script has
a `main()` guarded by `if __name__ == "__main__":`, so importing it runs nothing.

Lesson from a small-model comparison: with a small model, let code decide and let the model write the
sentence (the fixed workflow beat the tool-calling agents).

### Consolidated from Code/agents/ (learning notebooks and CrewAI-in-LangGraph hybrids)
| File | Concept |
|------|---------|
| `LangGraphLearning_menloparklab.ipynb` | General LangGraph learning notes |
| `YT_01_Learning_LangGraph_Agent_Executor_SamWitteveen.ipynb` | Agent executor pattern |
| `YT_02_Learning_LangGraph_Chat_Executor_SamWitteveen.ipynb` | Chat executor pattern |
| `YT_03_Learning_LangGraph_Agent_Supervisor__SamWitteveen.ipynb` | Multi-agent supervisor pattern |
| `multiagent_core.py` | Tool-using agent (web search, toggle case, sort string) built with `create_agent`; no UI import. `python multiagent_core.py "question"` |
| `langgraph_multiagent.py` | Thin Streamlit page over `multiagent_core.py`: `streamlit run langgraph_multiagent.py` |
| `langgraph_rajibdeb_01_how_to_langgraph_example_01.py` | Basic LangGraph walkthrough |
| `langgraph_rajibdeb_01_how_to_use_crew_ai_for_image_understanding.py` | CrewAI as a tool inside LangGraph (image understanding); reference only, its `crew_ai_crews` package is not in this repo |
| `langgraph_rajibdeb_01_how_to_use_crewai_to_solve_math.py` | CrewAI as a tool inside LangGraph (math solving) |
| `langgraph_rajibdeb_03_how_to_persist_shared_state_lg.py` | Shared state persistence with a checkpointer and `thread_id` (in memory; SQLite needs `langgraph-checkpoint-sqlite`) |

The two `..._crew*` files need a current `crewai` (in `environment.yml`; the release in `genai` is too old for
LangChain 1.x); LangGraph is the driving framework, hence they live here rather than in `Code/agents/crewai/`.

The SamWitteveen, menloparklab and podcast-workflow notebooks were written for early LangGraph: their legacy
LangChain imports were updated, but cells using `ToolExecutor`, `ToolInvocation` or `Graph` (removed from
LangGraph) still need rewriting to `ToolNode` and `StateGraph` (see `codebasics_8_HITL.py` for the pattern).

### Sub-project
- **`langgraphgroq/`**: one-node graph for `langgraph dev` (`graph.py`, `langgraph.json`). The folder name is
  historical: the default model is now LM Studio; Groq is a commented alternative.

## Key Concept
LangGraph models agent logic as a directed graph where nodes are Python functions and edges are routing conditions. `StateGraph` holds shared state between nodes; `END` terminates the graph.
