# TODO: TeachingDataScience

Focus: one of the four teaching subjects (QC, GT, AI, YS); prepare through 2027 (Notes md, then workshops at
colleges and corporates, then book), consult from 2028.

## Open
- [ ] Apply the Why, What, How shape to the public-facing "AI for X" decks in `LaTeX/` (not the syllabus decks).
  Pattern and reasoning: `FrugalAI/LaTeX/docs/why-what-how-plan.md`.
- [ ] Later, with a dry-run plan first: restructure the `LaTeX/` interior into the standard role folders
  (`templates/`, `seminars/`, `workshops/`, `onepagers/`, one folder per family). High risk: MLCoEP drivers.
- [ ] Git (author): commit the removal of the personal files in `Code/parsing/data/` and the third-party PDFs and
  images moved to Google Drive (`Code/txt2cad`, `Code/amd`, `Code/chatbot-multimodal`, `Code/claudecode/docs`).
- [ ] Decide whether to scrub the personal resumes and biodata from this public repo's git history
  (for example `git filter-repo`, then a force push). Originals are in `D:\Yogesh\Backup\TeachingDataScience_PersonalSamples`.
- [ ] natureofcode open items: see [`Code/natureofcode/TODO.md`](Code/natureofcode/TODO.md).

## Code upgrade (analysis and reasons: [`Code/UPGRADE_REPORT.md`](Code/UPGRADE_REPORT.md))
- [ ] Autonomous run of 2026-11-30: all five workstreams DONE (each reported its suites green; details in
  `Code/_upgrade_status/W1.md` to `W5.md`). Still to do: one combined rerun of every suite (TDS, TQT, TGT and FrugalAI,
  because packages were installed into `genai`); the first attempt was stopped by Windows for low memory. Run it with
  few other programs open, one folder at a time, then delete `Code/_upgrade_status/`.
- [ ] orgpedia: review the generated question-answer pairs by hand before using any as ground truth.
- [ ] indic/local: try it with an Indian-language model loaded in LM Studio (the HF cache has none).
- [ ] `genai` env: a stale faiss 1.7.4 in the user site-packages (`%APPDATA%\Python\Python310`) fails with a DLL error;
  remove it or install a numpy-2 `faiss-cpu`. Check which numpy actually imports (user site may shadow the env's).
  Install openjdk 11+ for `doc-parsing/opendataloader`.
- [ ] Licences of the third-party notebooks (attribution tables in ml, math, pandas, gnn, nlp READMEs): verify each
  source; the 25 mlcourse.ai notebooks in `ml/` are CC BY-NC-SA 4.0 (non-commercial: keep out of paid material).
- [ ] Git (author): `git rm -r --cached` the gnn PyG caches and downloads now in `.gitignore` (60 `.pt`, 100+ CSVs), if tracked.
- [ ] Five saved GitHub HTML pages pose as `.ipynb` (four `maths_tirthajyoti_*` in `math/`, `ml_decisiontree_bikeshare_exercise`
  in `ml/`): re-download the raw notebooks or remove them.
- [ ] Python 2 notebooks and scripts kept as xfail in the syntax tests (`ml/`, `nlp/`, `python/`): port with 2to3 or leave.
- [ ] `ml/ml_a_tfstar_SusanLi.ipynb` was ported to TF2 but not run: `tensorflow` in `genai` is broken; run it once TF works.
- [ ] `python/scraper.py` (a URL prober, does not run): keep or remove.
- [ ] URGENT (author): revoke the LlamaCloud API key that was hard-coded in `Code/llamaindex/tylerprogramming - 07 - llama parse.py`
  (removed from the file 2026-11-30, still in git history). Also revoke the old Google key from `google-adk/my_agent/.env`.
- [ ] LangGraph notebooks using the removed `ToolExecutor`, `ToolInvocation`, `Graph` (SamWitteveen YT_01 to YT_03,
  two menloparklab, UgoOsuji podcast): rewrite to `ToolNode` and `StateGraph`.
- [ ] llamaindex: port or retire the `run-llama-*` workshop notebooks and `llamaIndex_opensource_llms.ipynb` (removed agent
  APIs; need integrations not in `genai`).
- [ ] `SQLDatabaseChain` cells (langchain Cookbook Part 2, `langchain-06-agents`): `langchain-experimental` 0.3.4 does not
  import with langchain 1.x; upgrade it or drop the cells. The two CrewAI-in-LangGraph scripts in `langgraph/` can now use CrewAI 1.15 (installed).
- [ ] agents: implement the `agno/rag_agent.py` stub; check the Fireworks, Together and litellm model names in `prompting/`;
  test the a2a-mcp notebook; `crewai/researcher/.env` holds only a retired model id and is unused (delete).
- [ ] `genai` env after the installs (snapshot in `D:\Yogesh\Backup\genai_env_snapshots\`): chainlit no longer imports;
  gradio wants starlette<1; cirq-google wants protobuf<6; stale duplicate dist-info for protobuf, tomli, watchdog.
- [ ] opencode demo: confirm the default Groq model `openai/gpt-oss-20b` (in `config.py`) is still served.
- [ ] A test (or notebook smoke run) for every kept folder that has none.

Standing rule, applied when a deck is next delivered or rebuilt: black and white (rule in the
GitHub-level CLAUDE.md; search the deck for colour words first).
