# Agents

AI agents across several frameworks, one subfolder per framework, plus prompt-engineering notebooks that come
before any framework. LangGraph has its own top-level folder ([`../langgraph/`](../langgraph/)), because it is also
used for workflows that are not agents.

## Which framework, when

| Subfolder | Framework (tested version) | Model it runs on | Good for | Tests |
|---|---|---|---|---|
| [`agno/`](agno/) | Agno 3.2 | A local LLM server (LM Studio) | Small single agents: reasoning, web search | `test_agno.py` |
| [`google-adk/`](google-adk/) | Google Agent Development Kit 2.11 | Gemini (needs `GOOGLE_API_KEY` as an environment variable) | Single and multi-agent, tools, sessions, structured output | `test_tools.py` |
| [`crewai/`](crewai/) | CrewAI 1.15 | A local LLM server (LM Studio) or any OpenAI-compatible server | Role-based crews (job matching, blogging, trip planning); `researcher/` is a `crewai run` project | `test_crews.py` |
| [`langchain/`](langchain/) | LangChain 1.2, smolagents 1.26 | A local LLM server (LM Studio) | CAMEL role-play (core module plus Streamlit page); Hugging Face code agents | `test_langchain_agents.py` |
| [`a2a-mcp/`](a2a-mcp/) | Agent2Agent and MCP protocols | OpenAI | How agents talk to each other and to tools (notebook) | none |

All tests are offline: models are fakes or mocked servers, and network calls are mocked.

AutoGen was retired on 2026-11-30 (its API split into AG2 and `autogen-agentchat`); the old examples are in the
author's Drive references. Agents that need CrewAI inside LangGraph live in `../langgraph/`.

## Local model settings

Every example except Google ADK reads the same environment variables, so one LM Studio setup serves all of them:

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

Google ADK uses `GOOGLE_API_KEY` and, optionally, `GEMINI_MODEL` (default `gemini-3.5-flash-lite`).

## Other subfolders
- [`prompting/`](prompting/): prompt-engineering notebooks (`pe-*`, `pe_*`): ChatGPT, Gemini context caching,
  Mixtral, Code Llama, RAG, ReAct, PAL, function calling, litellm. Learn these before the frameworks. Code cells that
  used removed APIs (pre-1.0 `openai`, `langchain.llms`, `langchain.chat_models`, `initialize_agent` from
  `langchain`, `mistralai` 0.x, `google-generativeai`, the retired `text-davinci-003`) now use current ones; the
  saved outputs are from the old runs. The retired model ids in `pe-rag`, `pe-code-llama` and `pe-litellm-intro` were
  replaced on 2026-11-30 with ids from each provider's model or deprecation page (Fireworks `glm-5p3`, Together
  `Qwen/Qwen3.5-9B`, `anthropic/claude-opus-4-8`, `cohere_chat/command-a-03-2025`,
  `replicate/meta/meta-llama-3-70b-instruct`); a note at the top of each notebook gives the sources. Still dated: none
  of the new ids has been run (that needs provider accounts), the old `fireworks.client` calls are unchanged, and the
  Code Llama notebook's text and `[INST]` prompts still describe Code Llama.
- [`utils/`](utils/): model file utilities and a sample MP3. Both scripts are obsolete and kept for reference only:
  - `convert-llama-ggml-to-gguf.py` converts the old GGML model format to GGUF. GGUF replaced GGML in llama.cpp in
    2023, and current models are published as GGUF directly; the script also needs the `gguf` package (the
    `gguf-py` folder of a llama.cpp checkout, or `pip install gguf`). Use llama.cpp's current `convert_hf_to_gguf.py` for Hugging Face models instead.
  - `download_llama2.py` downloads the gated Llama 2 chat model with transformers. Llama 2 is superseded; to run a
    model locally, download a GGUF build in LM Studio (as all examples here assume) or use
    `huggingface-cli download`.
- `images/`: an LM Studio server screenshot.

## Setup
Each framework keeps its own environment file where it has one; everything also runs in the shared `genai`
environment:

```bash
conda env create -f environment.yml              # agents (LangChain, smolagents, Agno, prompting)
conda env create -f crewai/environment.yml       # crewai-scripts
conda env create -f google-adk/environment.yml   # google-adk
```

Tests, from this folder: `conda run -n genai python -m pytest agno google-adk crewai langchain -q`.
Keys are environment variables only, never a `.env` file in this public repo.
