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
- [ ] orgpedia: review the generated question-answer pairs by hand before using any as ground truth.
- [ ] indic/local: try it with an Indian-language model loaded in LM Studio (the HF cache has none).
- [ ] Decide on third-party notebooks in this public repo whose licence forbids or does not allow copying (checked
  2026-11-30, flagged in bold in the ml, math, pandas, gnn, nlp README tables): no licence stated (Susan Li, Leon van
  Bokhorst, laxmimerit, Raschka pandas, Radim Rehurek, DAT8, DeepFindr gnn-project, nishk23, PyData London, the churn
  notebook); non-commercial (mlcourse.ai, CC BY-NC-SA); copyleft (Raschka fibonacci, GPL 3; Damir Cavar, CC BY-SA).
  Options: keep with credit, replace with a link, or move to Drive.
- [ ] Sources still "to verify" in those tables: dinol, Kaggle Titanic scripts and tutorials, finalepoch, sanikamal,
  Udemy, Udacity, mohamemedterry, the DeepFindr Colab, and the notebooks with no author in the file name.
- [ ] `agents/prompting`: run `pe-rag`, `pe-code-llama`, `pe-litellm-intro` with provider keys to confirm the new model
  ids (set 2026-11-30 from provider pages) and move the Fireworks cells off the old `fireworks.client` API.
- [ ] Git (author): `git rm -r --cached` the gnn PyG caches and downloads now in `.gitignore` (60 `.pt`, 100+ CSVs), if tracked.
- [ ] Notebooks ported from Python 2 (ml spam filter, nlp word2vec and spaCy, python advanced overview) still use old
  library calls (`np.float`, `grid_scores_`, `get_feature_names`, gensim and spaCy 1.x) that compile but may fail when run.
- [ ] Author: the LlamaCloud key (was in `Code/llamaindex/tylerprogramming - 07 - llama parse.py`) and the Google key
  (was in `google-adk/my_agent/.env`) are deleted from all files but remain in git history and old backups: revoke them
  in the provider consoles, or scrub history with `git filter-repo` (with the resume item above).
- [ ] LangGraph notebooks using the removed `ToolExecutor`, `ToolInvocation`, `Graph` (SamWitteveen YT_01 to YT_03,
  two menloparklab, UgoOsuji podcast): rewrite to `ToolNode` and `StateGraph`.
- [ ] llamaindex: port or retire the `run-llama-*` workshop notebooks and `llamaIndex_opensource_llms.ipynb` (removed agent
  APIs; need integrations not in `genai`).
- [ ] `SQLDatabaseChain` cells (langchain Cookbook Part 2, `langchain-06-agents`): `langchain-experimental` 0.3.4 does not
  import with langchain 1.x; upgrade it or drop the cells. The two CrewAI-in-LangGraph scripts in `langgraph/` can now use CrewAI 1.15 (installed).
- [ ] agents: implement the `agno/rag_agent.py` stub; check the Fireworks, Together and litellm model names in `prompting/`;
  test the a2a-mcp notebook; `crewai/researcher/.env` holds only a retired model id and is unused (delete).
- [ ] `genai` env (snapshot in `D:\Yogesh\Backup\genai_env_snapshots\`): chainlit no longer imports; gradio wants
  starlette<1; cirq-google wants protobuf<6; stale duplicate dist-info for protobuf, tomli, watchdog. Fixed 2026-11-30:
  stale user-site faiss 1.7.4 moved to `D:\Yogesh\Backup\genai_env_snapshots\usersite_faiss_1.7.4`, faiss-cpu 1.16.0
  installed; Java from pip `jdk4py` (OpenJDK 25), put on PATH by `genai\etc\conda\activate.d\jdk4py_java_path.{bat,ps1}`.
- [ ] TensorFlow in `genai` is broken (fails on `tf.constant`); install a working CPU build (pip, dry run first) to run
  the TF2 port of `ml/ml_a_tfstar_SusanLi.ipynb`. (The automated attempt for this and the LangGraph, llamaindex,
  SQLDatabaseChain, CrewAI-in-LangGraph and agno items above was stopped by a model safety filter before it changed anything.)

Standing rule, applied when a deck is next delivered or rebuilt: black and white (rule in the
GitHub-level CLAUDE.md; search the deck for colour words first).
