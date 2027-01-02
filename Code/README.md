# Code

Runnable Python scripts and Jupyter notebooks demonstrating the concepts covered in the
`LaTeX/` slide decks, drawn from many contributors and courses, reorganized here by area.
Where a subdirectory has its own `README.md`, it has more detail (setup, features) than the
one-liner below; click through for that.

Standard setup for any subdirectory with an `environment.yml`:
```bash
conda env create -f Code/<subdir>/environment.yml
conda activate <env-name>
```

[`environment.yml`](environment.yml) in this folder defines the shared `genai` environment that the tests below use:
```bash
conda env create -f Code/environment.yml
```

Tests: every folder has offline tests (no model server, no network). Run one folder from `Code/` with
`conda run -n genai python -m pytest <folder> -q`. The notebook-heavy folders (ml, math, pandas, gnn, nlp, python,
pytorch, interview, dlcoep) have `test_notebooks_syntax.py`, which checks that every notebook cell and script compiles
without running it; legacy Python 2 and TensorFlow 1 material is listed there as expected failures with a reason.
Most notebooks are other authors' teaching material: each folder's README credits them.

## GenAI / Agents

| Directory | Covers |
|---|---|
| [`langchain/`](langchain/) | LangChain examples, fundamentals through advanced RAG and agent patterns |
| [`langgraph/`](langgraph/) | LangGraph examples covering stateful, graph-based agent orchestration |
| [`llamaindex/`](llamaindex/) | LlamaIndex fundamentals, RAG patterns, agents, Groq/Ollama/HuggingFace integrations |
| [`agents/`](agents/) | Agents by framework (tested: Agno 3.2, Google ADK 2.11, CrewAI 1.15, LangChain 1.2, smolagents 1.26): `agno/`, `google-adk/`, `crewai/`, `langchain/`, `a2a-mcp/`, plus `prompting/` notebooks; one README compares them |

LLM examples default to a local LM Studio model: set `LLM_BASE_URL` (default `http://localhost:1234/v1`), `LLM_API_KEY`
and `LLM_MODEL` (default `qwen/qwen3-1.7b`; `langgraph/llm_config.py` keeps its own documented default) to use another
OpenAI-compatible server. Cloud providers stay optional, with keys only in environment variables.

## RAG Applications

| Directory | Covers |
|---|---|
| [`rag/`](rag/) | A RAG learning ladder: `faq/` (FAQ matching), `multimodal/` (text, tables, images), `omni/` (structure-aware, LangGraph agent), `graph/` (knowledge graphs, with `dbpedia/` SPARQL), `resume/` (parse and chat with resumes) |

## LLM Fine-tuning & Serving

| Directory | Covers |
|---|---|
| [`fine-tuning/`](fine-tuning/) | Overview and examples of fine-tuning small language models (SLMs) |
| [`LOCAL_LLM_PLAN.md`](LOCAL_LLM_PLAN.md) | Running small LLMs/SLMs locally on modest hardware (measured tok/s, model picks, LM Studio/Ollama setup); strongest use case is offline, reproducible classroom demos |

## Document Parsing

| Directory | Covers |
|---|---|
| [`doc-parsing/`](doc-parsing/) | `docling/` (conversion examples and a Streamlit book-QA app) and `opendataloader/` (tutorial suite for `opendataloader-pdf`) |

## Deep Learning

| Directory | Covers |
|---|---|
| [`pytorch/`](pytorch/) | PyTorch fundamentals: tensors, neural networks, training loops, image classification |
| [`dlcoep/`](dlcoep/) | DLCoEP (deep learning for mechanical engineers, CoEP): CNN and RNN case-study scripts |
| [AI Bootcamp (upstream)](https://github.com/curiousily/AI-Bootcamp) | Venelin Valkov's AI Bootcamp notebooks (Python for AI, PyTorch, RAG, fine-tuning, agents); external link, no local copy |
| [`cpu-deep-learning/`](cpu-deep-learning/) | Train a small LSTM (sentiment) and an MLP (house prices) from scratch with PyTorch on a CPU, with tests and a Streamlit page (from FrugalAI, originally AIOOLL) |

## Classical Computer Vision

| Directory | Covers |
|---|---|
| [`classic-vision/`](classic-vision/) | Face detection (Haar cascades), motion detection (MOG2) and image analysis with OpenCV, no deep learning, with tests and a Streamlit page (from FrugalAI, originally AIOOLL) |

## Classical ML

| Directory | Covers |
|---|---|
| [`ml/`](ml/) | Notebooks covering classical ML algorithms and data analysis patterns |
| [`classic-ml/`](classic-ml/) | Spam detection and house prices with scikit-learn, several algorithms compared on one split, with tests and a Streamlit page (from FrugalAI, originally AIOOLL) |
| `math/` | Statistics and math tutorial notebooks (Bayes' theorem, hypothesis testing, distributions) |
| `pandas/` | Pandas tutorial notebooks |
| [`mlcoep/`](mlcoep/) | MLCoEP (AI-ML for mechanical engineers, CoEP): offline datasets and per-session scripts (`datasets/`, `sessions/`) |
| [`dscoep/`](dscoep/) | DSCoEP (data science for Robotics and AI, CoEP): time series and sensor data: scripts for the figures and numbers, simulated robot sensor data, and a test that runs every slide listing; Python and NLP lectures: dataset list, figure style and listing test |
| `python/` | Individual Python script examples (data structures, algorithms, Big-O, graphics) |
| [`natureofcode/`](natureofcode/) | Python ports of Daniel Shiffman's *The Nature of Code* examples: randomness, vectors, forces and oscillation (through Springs); later chapters not started |
| [`interview/`](interview/) | Coding-interview practice: LeetCode/PyTorch/DSA exercises |

## NLP

| Directory | Covers |
|---|---|
| [`nlp/`](nlp/) | NLP in learning order: `classic/` (NLTK, scikit-learn, gensim, CRF), `deep/` (PyTorch and Keras, attention, BiLSTM-CRF, knowledge graphs), `spacy/` (pipelines, Indic NER configs); README credits each notebook's author |

## GNN

| Directory | Covers |
|---|---|
| [`gnn/`](gnn/) | Graph Neural Networks with PyTorch Geometric: molecular property prediction, knowledge graphs |

## Indic Language

| Directory | Covers |
|---|---|
| [`indic/`](indic/) | `local/` (offline translation and chat through LM Studio), `sarvam/` (Sarvam AI speech, translation, TTS, OCR; Hugging Face Inference) and `marathi/` (Marathi text generation) |
| [`orgpedia/`](orgpedia/) | Generate question-answer pairs from a document with a local LLM (`qa_generator.py`), on a public Marathi government order |

## Project ideas (specs for students to build, no code yet)

| Directory | Covers |
|---|---|
| [`txt2cad/`](txt2cad/) | Text-to-CAD: design notes, a starter prompt and a flowchart |
| [`txt2sql/`](txt2sql/) | Text-to-SQL: design notes, a starter prompt and a banner image |

## Coding agents and tools

| Directory | Covers |
|---|---|
| [`coding-agents/`](coding-agents/) | `claudecode/` (Claude Code workshops, CadCam demo, example commands and skills) and `opencode/` (OpenCode chatbot demo); README compares the two |

---

**Note:** `Code/.gitignore` covers `__pycache__/`, `.ipynb_checkpoints/`, `.env`, `*.pyc`, and
model weights (`*.bin`, `*.pt`, `*.safetensors`) repo-wide.
