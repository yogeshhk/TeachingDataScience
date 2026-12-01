# Code folder upgrade report (2026-11-30)

Scope: every folder under `TeachingDataScience/Code/`, plus `TeachingQuantumTech/Code/` and
`TeachingGameTheory/Code/`. Goal (author): one `Code/` that holds what a student needs to learn ML, DL, NLP and
GenAI; every kept folder current, runnable, tested, and with a core class that any UI only calls.

How this was measured: a read-only inventory script (file mix, imports, UI frameworks, old-API patterns, newest file
date) and a baseline `pytest` run in the `genai` conda env for every folder that has tests. Notebooks were not executed.
The open actions are in `../TODO.md`.

## Baseline test run (genai env, 2026-11-30)

After the fixes below, all 17 suites exit 0 (re-run 2026-11-30): claudecode 5, fine-tuning 4, graphrag 10, mlcoep 1,
opencode 118, parsing 12 passed. The fixes:
- claudecode: was not failing; the suite passes (5). A stray numpy DLL message prints only when pytest starts in
  `claudecode/`; cosmetic.
- fine-tuning: `cuda_test.py` renamed `check_cuda.py`; new `test_finetuning.py` (formatting plus one LoRA step on
  SmolLM2-135M on the CPU, skipped if the model is not cached); fixed two bugs in `custom_finetuning_trainer.py`
  (`_format_dataset` was called without paths; `output_path` undefined when a path was given) and its path to another repo.
- graphrag: the demo `graphrag_langchain_test.py` renamed `graphrag_langchain_text.py`; both scripts moved to
  `langchain_community` imports (LangChain 1.x dropped `langchain.chains`) and to LM Studio by default (env vars
  `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`); new import test. Not run against a live model (LM Studio was off).
- mlcoep: `conftest.py` trains the model if missing; `test_api.py` is a real test with asserts and still runs as the lab script.
- opencode: `demo/conftest.py` puts `src/` on the path.
- parsing: the demo `docling_test.py` renamed `docling_demo.py`, local sample by default (ran: 28 s on the sample).

| Folder | Result (before fixes) | Cause when failing |
|---|---|---|
| agno | 7 passed | |
| chatbot-faqs | 14 passed | |
| chatbot-multimodal | 19 passed | |
| google-adk | 10 passed | |
| langgraph | 43 passed | |
| omni-rag | 9 passed | |
| classic-ml, cpu-deep-learning, classic-vision | 14, 16, 16 passed | moved in from FrugalAI today |
| TQT `ask_ihub` | 67 passed | |
| TGT `RanaNeetidnya` | 24 passed | |
| claudecode (`CadCamWorkshop`) | error | numpy DLL load failure when collected from `genai`; needs its own env or a fix |
| fine-tuning | no tests collected | only `cuda_test.py`, not a pytest file |
| graphrag | error | the test makes a live Groq call, and the model `llama3-70b-8192` is decommissioned |
| mlcoep | error | `session19_mlops/test_api.py` needs `mpg_model.joblib`, which only a training run writes |
| opencode | error | `ModuleNotFoundError: mychatbot` (package not on the path when run from `opencode/`) |
| parsing | error | `docling_test.py` downloads Docling models; the Hugging Face cache symlink fails on Windows without Developer Mode (WinError 1314) |

Everything else (about 500 notebooks and most scripts) has no test at all.

## Libraries in use versus installed

`genai` already holds current majors of the core stack: langchain 1.2 / langchain-core 1.6, langgraph 1.0,
llama-index 0.14, openai 2.32, transformers 4.57, google-genai 2.30. The code lags behind it:

| Old pattern | Where (files) | Move to |
|---|---|---|
| `from langchain.llms/.chat_models/.embeddings/.vectorstores` | langchain 20, langgraph 7, agents 5, crewai 3, curiosily 2, fine-tuning 1, llamaindex 1, orgpedia 1 | `langchain_openai`, `langchain_community`, `langchain_core` |
| `LLMChain`, `initialize_agent` | langchain 11, agents 4, curiosily 1, orgpedia 1 | LCEL (`prompt \| llm`) and `langgraph` prebuilt agents |
| llama-index legacy (`from llama_index import`, `ServiceContext`) | llamaindex 6, orgpedia 2 | `llama_index.core`, `Settings` |
| `openai.ChatCompletion` (pre-1.0 SDK) | agents 2, fine-tuning 1, langchain 1 | `OpenAI().chat.completions` |
| `google.generativeai` (old SDK) | agents 1 | `google-genai` |
| TF1 (`tf.Session`, `compat.v1`) | ml 1, nlp 1 | Keras 3 or PyTorch |

Installed packages that look far behind their current releases (latest version to verify before pinning):
`pyautogen` 0.1.6 (AutoGen has since been split into AG2 and `autogen-agentchat`), `crewai` 0.1.24, `agno` 1.8.1,
`trl` 0.13.0, `sentence-transformers` 3.0.1, `faiss-cpu` 1.7.4, `google-generativeai` 0.3.2 (deprecated).

House default for every LLM call: a local OpenAI-compatible server (LM Studio), with the provider a setting, as in
FrugalAI and `ask_ihub`. Cloud keys stay optional.

## UI and core separation

Already split (UI imports a local core): chatbot-faqs, classic-ml, classic-vision, cpu-deep-learning, claudecode
CadCamWorkshop, docling (both apps), gnn dashboard, omni-rag, parsing, TQT `ask_ihub` (`src/` package), TGT
`RanaNeetidnya` (`mads.py`).

Logic still inside the UI file (needs a core class):
- `agents/langchain_camel_agent.py` (Streamlit, 199 lines)
- `langgraph/langgraph_multiagent.py` (Streamlit, 203 lines)
- `opencode/demo/src/mychatbot/app.py` (Streamlit, 142 lines)

`RanaNeetidnya/src/streamlit_mads_main.py` is 615 lines over a core; check it holds no logic of its own.

## Recommendation per folder

Keep and upgrade (core teaching material):

| Area | Folders | Notes |
|---|---|---|
| Python and maths basics | python, math, pandas | Curate `python/` (85 loose scripts, no README); add READMEs |
| Classical ML | ml, classic-ml, mlcoep | `ml/` is 462 MB and 163 third-party notebooks: curate to a core set, data to Drive |
| Deep learning | pytorch, cpu-deep-learning, dlcoep, gnn | `gnn/` carries 60 `.pt` files and 104 CSVs: check what is tracked |
| NLP | nlp, dnlp, spacy | Merge `nlp` (2023) and `dnlp` (2024) into one; replace TF1 |
| LLM frameworks | langchain, langgraph, llamaindex | The main upgrade job (old APIs above) |
| Agents | agents, crewai, agno, google-adk | One `agents/` with a subfolder per framework; AutoGen and CrewAI need a rewrite for current versions |
| RAG and documents | chatbot-faqs, chatbot-multimodal, omni-rag, parsing, docling, opendataloader, graphrag | Docling appears in four folders: one parsing folder, one RAG ladder (FAQ, multimodal, graph) |
| Fine-tuning | fine-tuning | Add a CPU smoke test; most notebooks need a GPU |
| Indic | sarvam, mahamarathi, spacy Indic configs | Merge into one `indic/` folder |
| Coding agents | claudecode, opencode | Workshop material; merge opencode into claudecode as "coding agents"; fix both test runs |
| Course code | mlcoep, dlcoep, natureofcode, interview | Keep as is; fix the mlcoep test |

Move out of `Code/` or drop (third-party copies, no code, or not AI):
- `curiosily_ai_bootcamp/`: done 2026-11-30. Moved to Drive `Teaching/DataScience/References/curiosily_ai_bootcamp`;
  `README.md` links the upstream.
- `AIinGraphs/`: done 2026-11-30. Moved to Drive `Teaching/DataScience/References/AIinGraphs`.
- `amd/`: done 2026-11-30. The three notebooks moved to Drive `Teaching/DataScience/References/AMDAcademy/notebooks`.
- `chromeext/`: done 2026-11-30. LifeTimer moved to `yogeshhk/tools/LifeTimer`.
- `txt2cad/`, `txt2sql/`: decided 2026-11-30, kept in `Code/` as project specs (README heading "Project ideas").
- `dbpedia/`: decided 2026-11-30, kept as the SPARQL and knowledge-graph examples; joins `graphrag/` in the merge step.
- `orgpedia/`: decided 2026-11-30, rework into one "generate Q&A from a document" example (core class, test, LM Studio)
  on one small public government order; the other PDFs, the xlsx and the copied essay go to Drive References.

Decided 2026-11-30: `ml/`, `nlp/`, `dnlp/`, `math/`, `pandas/` and `gnn/` keep every notebook; each README gets a
table crediting each source and its licence. Check that the `gnn/` `.pt` weights and CSVs are not bloating git.

Licence note: much of `ml/`, `nlp/`, `dnlp/`, `math/`, `pandas/`, `gnn/` and `curiosily_ai_bootcamp/` is other
authors' notebooks (file names carry the author). This repo is public; the parent rule says third-party material never
goes into a public repo. Each folder needs a keep-with-attribution or move-to-Drive decision.

## TeachingQuantumTech/Code

- `ask_ihub`: healthy (67 tests pass, core in `src/`). Keep.
- `qiskit`, `epython`, `cirq`, `pennylane`, `numpy_scipy`: a handful of small scripts, already on the current Qiskit
  API (`qiskit_aer.AerSimulator`), but with no README, no environment file and no test; the quantum libraries are not
  in `genai`. Merge into one `quantum-basics/` with an `environment.yml` and a smoke test per script.
- `Serrano/lqc-textbook-main`: a copy of a third-party textbook repo (27 notebooks): link the upstream instead.
- `claudecode/`: Claude settings only, no code.

## TeachingGameTheory/Code

- `RanaNeetidnya`: tests pass (24). The default model in `llm_adapter.py` is still Groq's cloud
  `llama-3.3-70b-versatile`, and the Ollama path uses its own client; move to the LM Studio OpenAI-compatible default
  used elsewhere, bring langgraph and the other libraries to current versions, and confirm the Streamlit page holds no
  logic.

## Decisions taken (author, 2026-11-30)

- Moved out: curiosily_ai_bootcamp, AIinGraphs, amd (to Drive References), chromeext (to `yogeshhk/tools`).
- Kept: txt2cad, txt2sql (as project specs), dbpedia (joins graphrag), orgpedia (reworked as Q&A generation).
- Third-party notebooks (ml, nlp, dnlp, math, pandas, gnn): keep, with an attribution table per README.
- Merges: `agents/` (agents, crewai, agno, google-adk; done 2026-11-30, 72 files, tests 17 passed; the Manim
  fine-tuning notebook went to `fine-tuning/`); `rag/` and `doc-parsing/` (done 2026-11-30: faq, multimodal,
  omni, graph with dbpedia, resume; docling, opendataloader; 148 files, tests 64 passed; resume gitignore rules moved); `nlp/` (nlp, dnlp, spacy; done 2026-11-30 as `classic/`, `deep/`, `spacy/`, 108 files, README with attribution);
  `indic/` (sarvam, mahamarathi as `marathi/`); `coding-agents/` (claudecode, opencode). All merges done
  2026-11-30; every move checked by file count and bytes, every moved test suite re-run green.

## Autonomous run (started 2026-11-30, author away)

Author decisions for this run: install needed packages into `genai` (snapshot before any install:
`D:\Yogesh\Backup\genai_env_snapshots\genai_{conda,pip}_2026-11-30.txt`; restore with
`conda install -n genai --file <conda snapshot>` or `pip install -r <pip snapshot>`); AutoGen retired (examples moved to
Drive `Teaching/DataScience/References/AutoGen_examples`, done).

Five parallel workstreams. Each writes its live status to `Code/_upgrade_status/W<n>.md` (delete that folder when all
are done). To resume after an interruption: read those files, then continue the open items in `../TODO.md`.

| Stream | Scope |
|---|---|
| W1 | `langchain/`, `langgraph/`, `llamaindex/`: port to the installed APIs, LM Studio default, `langgraph_multiagent.py` core split, tests |
| W2 | `agents/` (crewai, agno, google-adk, langchain, prompting, a2a-mcp, utils): current releases, `langchain_camel_agent.py` core split, tests |
| W3 | `rag/`, `doc-parsing/`, `orgpedia/`, `indic/`: upgrades, retired Groq defaults, docling scratch, orgpedia rework, local Indic path, tests |
| W4 | `ml/`, `math/`, `pandas/`, `gnn/`, `nlp/`, `python/`, `pytorch/`, `interview/`, `dlcoep/`: attribution tables, TF1 removal, `python/` README, notebook syntax tests |
| W5 | TeachingQuantumTech `Code/` (quantum-basics merge, Serrano link), TeachingGameTheory `RanaNeetidnya`, `coding-agents/opencode` core split |

After all streams: rerun every suite in TeachingDataScience, TeachingQuantumTech, TeachingGameTheory and FrugalAI
(installs into `genai` may affect FrugalAI).

Status at the end of the run (2026-11-30): all five streams done and reported green in their own runs (W1 125 tests,
W2 58, W3 196 plus 2 skipped, W4 496 plus 24 expected failures, W5 quantum-basics 10, ask_ihub 67, RanaNeetidnya 50,
opencode 134). Installed into `genai`: crewai 1.15.28, agno 3.2.1, google-adk 2.11.0, smolagents 1.26.0, qiskit 2.4.2,
qiskit-aer 0.17.2, cirq 1.5.0, pennylane 0.42.3, with side upgrades (protobuf 4 to 6, opentelemetry 1.42, chromadb
1.5.9, fastapi 0.141, starlette 1.7, grpcio 1.85, google-auth 2.63, tenacity 9, rich 14).

Combined rerun, one folder at a time (2026-11-30, after the author's commit): every suite green. FrugalAI 518 passed,
16 skipped (unchanged by the installs); TeachingDataScience 33 suites, about 1,300 tests, only the listed expected
failures; TeachingQuantumTech quantum-basics 10 and ask_ihub 67; TeachingGameTheory RanaNeetidnya 50. `natureofcode`
gained a compile test (31). The temporary `_upgrade_status/` folder is deleted.

## Suggested order

Decide the moves first (they shrink the work), then fix the broken test runs, then upgrade one area at a time
(LLM frameworks, agents, RAG, NLP, ML), then the core-class splits, then TQT and TGT. Each step ends with the
folder's tests passing in `genai`.
