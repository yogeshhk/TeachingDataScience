# GraphRAG: Graph-based Retrieval Augmented Generation

Scripts demonstrating knowledge graph construction and graph-based QA using LangChain's `NetworkxEntityGraph` and `GraphQAChain`, with a local model in LM Studio as the LLM backend (any OpenAI-compatible server works).

## Files

| File | Description |
|------|-------------|
| `graphrag_langchain_spicejet.py` | Builds a flight-network graph from CSV and answers route queries |
| `graphrag_langchain_text.py` | Minimal example: builds a graph from plain text sentences and runs QA |
| `test_graphrag.py` | Offline tests (no model call): the distance labels, the LangChain imports both scripts use, and the `dbpedia/` helpers |

## Setup

Use the `genai` conda environment (langchain 1.x, langchain-openai, langchain-community, networkx, pandas). Start LM
Studio's server with a chat model loaded (default `qwen/qwen3-1.7b`). To use another server, set `LLM_BASE_URL`,
`LLM_API_KEY` and `LLM_MODEL` (for Groq: `https://api.groq.com/openai/v1`, your key, a current model id).

## Running

```bash
# Requires data/flight_network_spicejet.csv
python graphrag_langchain_spicejet.py

# Self-contained example with hardcoded text
python graphrag_langchain_text.py

# Offline tests
python -m pytest test_graphrag.py -q
```

## Architecture

```
Text / CSV  ->  GraphIndexCreator / manual edges  ->  NetworkxEntityGraph
                                                          |
                                                    GraphQAChain (LLM)
                                                          |
                                                    Natural language answer
```

## Notes

- Both scripts use `ChatOpenAI` pointed at an OpenAI-compatible URL (LM Studio by default), so changing the server is
  only a matter of three environment variables.
- `GraphQAChain` now lives in `langchain_community` and needs `allow_dangerous_requests=True`, because the model's
  output is used to query the graph.
- Reference: [LangChain GraphRAG article](https://medium.com/data-science-in-your-pocket/graph-analytics-relationship-link-prediction-in-graphs-using-neo4j-79a81716e73a)
