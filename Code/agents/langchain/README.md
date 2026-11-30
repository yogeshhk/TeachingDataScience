# LangChain Agents

Two agent examples on current libraries (LangChain 1.2, smolagents 1.26), both on a local OpenAI-compatible model
server (LM Studio by default).

| File | What it is |
|---|---|
| `camel_core.py` | CAMEL role-play (an AI user and an AI assistant solve a task together): all the logic, no UI |
| `langchain_camel_agent.py` | Thin Streamlit page over `camel_core` |
| `langchain_transformer_agents.py` | Hugging Face code agent (smolagents) with a cat-image tool and a web-page tool |
| `test_langchain_agents.py` | Offline tests: fake chat models, mocked network, Streamlit `AppTest` for the page |
| `images/` | Screenshots of the CAMEL page |

## Model settings

| Variable | Default |
|---|---|
| `LLM_BASE_URL` | `http://localhost:1234/v1` |
| `LLM_API_KEY` | `lm-studio` |
| `LLM_MODEL` | `qwen/qwen3-1.7b` |

## Running

```bash
conda activate genai
streamlit run langchain_camel_agent.py     # the page
python camel_core.py                       # the same role-play in the console
python langchain_transformer_agents.py     # needs network for the cat image and the article
python -m pytest test_langchain_agents.py -q
```

`CamelRolePlay` takes a `model_factory(temperature)`, so any LangChain chat model can be plugged in (the page used
Vertex AI before; pass a factory that returns `ChatVertexAI` or `ChatGoogleGenerativeAI` to go back to Google).

## Notes on the port

- LangChain 1.x has no `langchain.llms` or `langchain.chains`; the CAMEL code needs only `langchain_core`
  (messages, prompt templates) and `langchain_openai.ChatOpenAI`.
- `transformers.tools` (`HfAgent`, `OpenAiAgent`) was removed from transformers; the script now uses smolagents,
  the library that replaced it. The remote image generation and editing tools and the text-to-speech playback of
  the old script were dropped (see the docstring in the file).
