# LangChain Examples

LangChain code samples from multiple contributors, covering fundamentals through advanced RAG and agent patterns.

## Setup
The author's shared conda env is `genai`. On a fresh machine:
```bash
conda env create -f environment.yml
conda activate langchain
```

## Default model: a small local model, no key
Every script gets its chat model from `local_llm.get_llm()`: LM Studio's OpenAI-compatible local server.
Load a small model in LM Studio (default id `qwen/qwen3-1.7b`), start the server (Developer tab), then run a
script, for example `python langchain_helloworld.py`. Change the model with environment variables:

| Variable | Default |
|----------|---------|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` (ignored by LM Studio) |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

Cloud providers (Groq, OpenAI) remain optional alternatives, shown as comments in `local_llm.py`; keys only ever
come from the environment.

## Contents

### Cookbooks (recommended starting point)
- `langchain Cookbook Part 1 - Fundamentals_gkamradt.ipynb`: chains, prompts, models, output parsers
- `langchain Cookbook Part 2 - Use Cases_gkamradt.ipynb`: QA, summarization, extraction, evaluation

### 101 Series (colinmcnamara): Streamlit integrations
Notebooks `langchain_101-1` through `langchain_103` build a streaming document-search chat UI step by step.

### Scripts (current LangChain 1.x API)
Each script has a `main()` and runs only under `if __name__ == "__main__":`, so it can be imported and tested.
- `langchain_helloworld.py`: prompt, model and parser joined with LCEL (`prompt | llm | parser`)
- `langchain_v1_lcel.py`: one chain run four ways (stream, async invoke, async stream, batch)
- `langchain_v1_prompts.py`: `PromptTemplate` and `ChatPromptTemplate`
- `langchain_v1_models.py`: message lists; LM Studio by default, in-process llama.cpp (`MODEL_KIND=llamacpp`, `GGUF_PATH`) as an option
- `langchain_memory.py`: conversation memory with `RunnableWithMessageHistory`
- `langchain_v1_memory.py`: the same idea wired by hand with a chat message history
- `langchain_v1_agent.py` / `langchain_v1_createagent.py`: tool-calling agents with `create_agent`
- `langchain_v1_ner.py`, `langchain_v1_senitmentanalysis.py`: extraction and classification chains
- `langchain_v1_rag.py`: RAG over `data/ag-studio.pdf` with local embeddings and Chroma
- `langchain_marcus.py`: Q&A bot over a folder of documents (ported from gpt_index to `llama_index.core`)

### Advanced Topics
- `langchain_Advanced_RAG_lucifertrj.ipynb`: hybrid search, reranking
- `langchain_Embedchain_RAG_lucifertrj.ipynb`: Embedchain-based RAG
- `langchain_Agents_SQL_Database_Agent_Nichite.ipynb`: SQL agent
- `langchain_dair-ai-prompt_engg-lecture.ipynb`: prompt engineering patterns

## Tests
Offline (fake models, the network is blocked in `conftest.py`):
```bash
conda run -n genai python -m pytest -q
```

## Note on API versions
The scripts use the LangChain 1.x API. In the notebooks, legacy imports were moved to their current packages
(`langchain_openai`, `langchain_community`, `langchain_core`, `langchain_text_splitters`); classic chains,
memory and agents (`LLMChain`, `ConversationChain`, `initialize_agent`) now come from `langchain_classic`, the
compatibility package, so the notebooks keep their original structure. Their model choices are the original
authors' and may need a key or a current model id. `SQLDatabaseChain` cells still need `langchain_experimental`
with a LangChain 1.x compatible release.
