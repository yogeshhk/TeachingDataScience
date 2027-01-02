# Authoring and development notes (TeachingDataScience)

Detailed conventions for the LaTeX decks and the `Code/` projects. `CLAUDE.md` at the repo root holds the
short hard rules and points here; every how-to lives only in this file.

## Style Conventions

User-visible markdown (`README.md`, `CONTRIBUTING.md`,
`Code/README.md`, and similar) must not use em-dashes; use a colon, comma or semicolon. Internal
files (`CLAUDE.md`, templates) are exempt.

A `PreToolUse` hook (`.claude/hooks/check-em-dash.ps1`, wired in `.claude/settings.json`) blocks
any `Edit`/`Write` to a `.tex` or `.md` file (except `CLAUDE.md`) whose new content contains a
literal em-dash outside `%` comments and `lstlisting`/`verbatim` blocks. A literal `--`/`---`
outside those triggers a non-blocking warning. The hook reads stdin through a UTF-8 `StreamReader`,
not `[Console]::In`, which mangles multi-byte UTF-8 through the legacy codepage. If it stops
catching em-dashes, suspect that first.

## LaTeX Build System

Compile from the `LaTeX/` directory with MikTeX's `texify`, one driver at a time:
```bat
cd LaTeX
texify -cp Main_Seminar_AI_HandsOn_ClaudeCode_Presentation.tex
```

### Compile policy
- **Per-session MLCoEP drivers** (the MLCoEP workflow below): compile without asking.
- **Anything else: ask first.** Never run `make_all.bat` or the combined `Main_Course_MLCoEP_*` driver,
  and do not run any other mega-deck compile (multi-workshop or full-course). Work at single-seminar or
  single-workshop scale.
- `Main_Course_GenerativeAI_*` has never compiled end to end. It is a pdflatex/Beamer large-deck
  instability (a non-converging `Overfull \hbox` loop), not a bug in any frame; do not compile it to
  chase the problem.

### Compiled output policy
This repo is public. **Compiled decks (`Main_*.pdf`) and build litter (`.aux .log .nav .out .snm
.toc .vrb`) are never committed** (gitignored at `LaTeX/.gitignore`). `LaTeX/images/*.pdf` are source
assets and are unaffected.

**MLCoEP session decks:** the compile and PDF-destination rule lives only in the GitHub-level `CLAUDE.md`.
Other decks are copied to `Publications/Presentations/` after a local compile.

## LaTeX Architecture

### 3-level content hierarchy
```
Course (40hr)     Main_Course_*_{Presentation,CheatSheet}.tex
                    -> course_*_content.tex -> \input{workshop_*_content}
Workshop (4-16hr) Main_Workshop_*_{Presentation,CheatSheet}.tex
                    -> workshop_*_content.tex -> \input{seminar_*_content}
Seminar (1hr)     Main_Seminar_*_{Presentation,CheatSheet}.tex
                    -> seminar_*_content.tex -> \input{<domain>_<topic>}
```
Every deliverable has two outputs sharing one content file:
- `Main_*_Presentation.tex`: Beamer (`template_presentation.tex`)
- `Main_*_CheatSheet.tex`: two-column landscape article (`template_cheatsheet.tex`); seminars use
  `multicols{3}`, workshops `multicols{2}`

**Never use a float (`table[h]`, `figure`) in a content file that feeds a CheatSheet.** Floats
cannot be placed inside `multicols` and are silently dropped: no error, no warning. Use
`\begin{center}` + a bare `tabular`. Only visible by rendering the PDF.

**Two-column `adjustbox`+`minipage` frames need `%` line-endings.** The side-by-side convention
(text ~0.55`\linewidth`, diagram ~0.4`\linewidth`) leaves no room for inter-line spaces. End those
lines with `%` (`\end{minipage}%`, `}%`, `\hfill%`, `\adjustbox{valign=t}{%`), or the right
minipage wraps below the left and runs off the slide; the only log signal is one `Overfull \vbox`.
Apply this to every new two-column frame and render the page to confirm.

`beamerarticle` in `template_cheatsheet.tex` lets Beamer frames compile in article mode. Both
templates load `upquote` after `listings` so code quotes render straight.

**Silent vertical overflow is common and never warns.** A TikZ diagram or a code block followed by
prose can overflow a frame or a narrow CheatSheet column with no `Overfull` warning. Render suspect
pages (`pdftoppm -png -r 100 -f N -l N`) and look. For diagrams under the two-column convention,
wrap in `\adjustbox{max width=\linewidth, max totalheight=<value>}`; width-only capping does not
stop vertical overflow.

`template_presentation.tex`'s `lstset` carries `belowskip=-15pt`, so body text directly after
`\end{lstlisting}` is pulled into the code box. Fold a short trailing sentence into the listing as
a final `#` comment line.

### Naming conventions
- Topic files: `<domain>_<topic>.tex` (e.g. `maths_linearalgebra_matrices.tex`)
- Content aggregators: `<type>_<subject>_content.tex`
- Drivers: `Main_[Course|Seminar|Workshop]_<Subject>_[Presentation|CheatSheet].tex`
- Every Seminar and Workshop **must** have both a `_Presentation.tex` and `_CheatSheet.tex` driver
- DSCoEP drivers carry a two-digit lecture number so that sorting gives the teaching order:
  `Main_Seminar_DSCoEP_<No.>_<Unit>_<Topic>_{Presentation,CheatSheet}.tex`. The Python overview is zero; the
  numbers are the `No.` column of `Admin/Course_DS_CoEP_plan.csv`. Time series decks have none yet; if they are
  taught, they are numbered after the NLP ones. Content files keep their topic-only names.
- `_Short` on a **driver**: shorter-duration variant sharing topic files with its parent via the
  `X.tex`/`X_short.tex` comment-sync pattern
- `_overview` on a **topic file**: deep standalone treatment outside the `X.tex`/`X_short.tex`
  relationship
- `_Overview` on a **driver**: minimal single-section seminar making an `_overview.tex` topic file
  independently reachable (no References section, by design)

### Sibling-file sync rule
Whenever a `.tex` file being edited has an `X.tex`/`X_short.tex` comment-sibling, read the sibling
too, even if the driver does not `\input` it. Any frame added, removed or materially edited in one
must have its comment/uncomment state mirrored in the other. **Count *live* (uncommented) frames,
not raw `\begin{frame}` occurrences, when judging a deck's size**; raw counts overstate it.

Default to the full (`X.tex`) sibling over `_short` unless there is a genuine duration reason. Check
both before assuming one is current.

**Shared topic file:** `dl_rnn.tex` is also `\input` by `seminar_deeplearning_foundations_content.tex`.
After a change to it, recompile the Workshop DL driver (`Main_Workshop_DL_*`) as well.

**Always invoke `/upgrade-deck` itself rather than reconstructing its checklist from memory.**
Manual passes have silently skipped items such as the prose-dash sweep.

### Orphan-file tooling
`LaTeX/find_orphan_tex.py` finds `.tex` files not reachable via `\input`/`\include` from any
`Main_*.tex` driver (the reverse of the `latex-audit` skill's `inputs` mode). It excludes
`images/*.tex` and `backup`/`_backup`/`_retired`. Run it after any bulk rename or reorganization,
and re-run `latex-audit inputs` to check `\input` resolution.

### Frame boilerplate
```latex
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
\begin{frame}[fragile]\frametitle{Slide Title}
\begin{itemize}
\item Point one
\end{itemize}
\end{frame}
```
A section divider is a frame with an empty `\frametitle{}` and `{\Large Section Heading}` centred.

To add a topic: create `LaTeX/<domain>_<topic>.tex`, `\input{<domain>_<topic>}` it inside the relevant
`seminar_*_content.tex`, and put images in `LaTeX/images/`.

## AI for X seminars

Every "AI for X" seminar is a core plus a domain part. A new one needs only its domain files, one content file
(`seminar_ai_for_<x>_content.tex`) and two drivers.

- **Core (Part A):** what AI and generative AI are, how an LLM works and where it fails, how to prompt (CRAFT).
  Non-tech: `ai_core_nontech_{whatisai,limits,prompts}`. Tech: `ai_core_tech_*` (same CRAFT frames with engineering
  examples, plus the mechanisms behind each limit).
- **Domain (Part B):** files `ai_for_<x>_*.tex` opening with a section divider: why it matters to this audience; the
  work in stages with CRAFT prompt examples (the bulk); responsible use; start-small action plan and references.
- Close with `ai_for_wrapup` and `ai_refs`.
- Authors deck guardrails: describe publisher AI policies in general terms and send authors to each publisher's own
  submission guidelines; no invented statistics; no claims about named companies. Books, articles and papers stay in
  one deck. Its text is written by hand (AI-written content is not allowed there).
- Author decisions: trim by commenting frames in place, never delete; no `_short` sibling for now; the sandwich demo
  (`llm_promptengg_sandwich`) is an optional add-on, not in the Authors deck. Education examples stay in the Educators
  domain files.
- Optional promo slides: `promo_book_*` and one-slide `promo_paic`; `promo_macros.tex` shows a placeholder until the
  cover or QR image exists.
- A shared core changes every deck that includes it, so recompile each of them after a core fix.
  `Main_Course_GenerativeAI_*` does not include the cores.

## Course structure (reference)

- **Machine Learning** (40hr): `course_machinelearning_content.tex`, with `seminar_ml_*_content.tex`
  seminars.
- **Maths for ML** (24hr): `course_maths4ml_content.tex`; seminars named
  `Main_Seminar_MathsML_<Topic>_<Subtopic>_*`.
- **Python** (16hr): `course_python_content.tex`; Basic and Advanced workshops, also usable
  standalone.
- **Reinforcement Learning**: `workshop_reinforcementlearning_content.tex`; seminars named
  `Main_Seminar_ML_ReinforcementLearning_<SubTopic>_*`.
- **CareerInDataScience**: Full and Short variants sharing topic files via the comment-sync pattern.
- **MLCoEP** ("AI-ML for Mechanical Engineers", CoEP course): independent sessions, each
  `seminar_mlcoep_session_<N>_content.tex` with its own driver pair
  `Main_Seminar_MLCoEP_Session_<N>_<ShortName>_{Presentation,CheatSheet}.tex`. The per-session drivers
  are not in the repo; `LaTeX/create_seminar_drivers_fixed.sh` holds the driver templates and the
  session short names. A driver pair belongs in `LaTeX/` root only while compiling: compile, verify,
  copy the PDFs as the compiled output policy above says, then remove the pair. Optional cuts are
  `%`-commented with an "Optional" marker; restore by uncommenting.
  Offline data and scripts are in `Code/mlcoep/`. `ml_pca`, `ml_kmeans` and `ml_production` are
  shared with the generic seminar decks, so edits there affect both.
  `course_mlcoep_content.tex` chains all sessions into one combined driver (very slow, never verified);
  never compile it.
- **DLCoEP** (deep learning for mechanical engineers, CoEP): separate lectures, named by topic and not
  numbered. The CNN lecture (`seminar_dlcoep_cnn_content.tex`) uses `dl_cnn.tex` and the case-study deck
  `dl_cnn_digits_case_study.tex`. The RNN lecture (`seminar_dlcoep_rnn_content.tex`) runs `dl_rnn.tex` (plain
  RNN only), `dl_gru.tex`, `dl_lstm.tex`, `dl_rnn_readouts.tex`, `dl_rnn_temperature_case_study.tex` and
  `dl_rnn_summary.tex`, in that order. `dl_lstm_deepdive.tex` is the long LSTM and GRU deck used only by the
  DL foundations seminar. Code is in `Code/dlcoep/`.
- **DSCoEP** (data science for Robotics and AI, CoEP): CheatSheet layout is in `dscoep_cheatsheet_settings.tex`, the
  core path tag `\coretag` in `dscoep_core_tag.tex`; only DSCoEP drivers load them. A topic file that uses the tag
  starts with `\providecommand{\coretag}{}`, because other courses share it. In `Code/dscoep/`: `slide_data.py`
  (datasets), `slide_style.py` (figures) and `test_slide_listings.py` (runs the slide listings).
- `_overview.tex` topic files (`dnlp_intro_overview`, `data_intro_overview`, `dl_intro_overview`,
  `nlp_embedding_overview`) each have a minimal standalone `_Overview` seminar driver.

### Local LLM (Qwen3)
In-process Qwen3 can replace Groq for plain chat but not for tool calling; the detail is in
`Code/LOCAL_LLM_PLAN.md` (the in-process Qwen3 section).

## Code Directory

Each `Code/` subdirectory is one library or topic; the map of directories is in
[`Code/README.md`](Code/README.md). There is no single build or test command; run scripts per
subdirectory.

### Environment setup (conda)
```bash
conda env create -f Code/<subdir>/environment.yml
conda activate <env-name>
```
Python uses conda only. Do not create `venv/` or `.venv/`.
`Code/environment.yml` defines the shared `genai` env that the tests use; when a folder gains a dependency,
add it there too.

After adding, removing or retitling a driver, regenerate the root `CATALOG.md` with
`python LaTeX/make_catalog.py`.

`Code/.gitignore` covers `__pycache__/`, `.ipynb_checkpoints/`, `.env`, `*.pyc`, model weights
(`*.bin`, `*.pt`, `*.safetensors`), `node_modules/`, `.pytest_cache/`, `.ruff_cache/`,
`.benchmarks/`.

### Sub-projects with their own config
- `Code/coding-agents/claudecode/MyWorkshop/` and `Code/coding-agents/claudecode/CadCamWorkshop/`: own `CLAUDE.md`
- `Code/agents/crewai/researcher/`: `pyproject.toml` (run with `crewai run`; see its README)

### Security note
Keys never live in the repo, not even in a gitignored `.env`: set them as environment variables (the
`Code/agents/google-adk` README shows `GOOGLE_API_KEY`).

## Test Suite

Each directory with Python scripts keeps its `test_*.py` next to the code (for example
`Code/rag/faq/test_chatbot_faqs.py`, `Code/langgraph/test_llm_config.py` and the tests under
`Code/langgraph/react_demo/` and `Code/langgraph/workflow_demo/`). Run them with `pytest` in the
`genai` conda env:
```bash
conda activate genai
cd Code/<subdir>
python -m pytest test_*.py -v
```
The suites under `rag/` (`faq/`, `multimodal/`, `omni/`, `graph/`, `resume/`) and `agents/` (`agno/`,
`google-adk/`) can also be run from the repo root with one `conda run -n genai python -m pytest`
command listing their test files.

### Test design notes
- No real API calls: LLM and embedding clients are mocked with `unittest.mock`.
- No model downloads: `transformers` model loading is patched at function level.
- The `google-adk` tests mock the `adk` package (not installed everywhere).
- The `rag/omni` `TestOmniIngestorStructure` tests skip if a `datasets` circular import occurs in a
  combined session; they pass in isolation.
- `opendataloader-pdf` wraps a Java JAR: **Java 11+ must be on PATH** before any tutorial runs
  (`conda install -n genai -c conda-forge openjdk=11`). Tutorial 09 (OCR) also needs the hybrid
  backend: `opendataloader-pdf-hybrid --port 5002 --force-ocr`.
