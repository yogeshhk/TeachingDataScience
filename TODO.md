# TODO: TeachingDataScience

Focus: one of the four teaching subjects (QC, GT, AI, YS); prepare through 2027 (Notes md, then workshops at
colleges and corporates, then book), consult from 2028.

## DSCoEP: Data Science for third-year Robotics and AI (author, 2026-12-25)

Co-taught. About one hour a week, 18 hours in all (6 per topic, as the syllabus gives), one deck per hour. Syllabus: the author's Desktop,
`ds1.jpg` (scheme), `ds2.jpg` (co-teacher), `ds3.jpg` (author).

The co-teacher covers: introduction to data science and statistics, predictive modelling and machine learning, data
mining. The author covers: frameworks and visualisation, data science using Python, natural language processing.

- Decided (author, 2026-12-25): **time series and sensor data** replaces the MapReduce-led topic. It helps students in
  their projects and the author has worked in the domain.
- [ ] Author: review the Python and NLP decks (PDFs in ToPrint). Several run well past 60 slides; the presenter skips.
- [ ] Author: send the approval mail for replacing the unit (draft is outside the repo), with the syllabus PDF.
- [ ] Review the draft session plan, `Admin/Course_DS_CoEP_plan.md`.
- [ ] Author decides on the judgement calls left in `DSCoEP_review.md` (beside the repos): the syllabus gaps (Jupyter,
  machine translation, overlap with the co-teacher). Deck lengths stay: the presenter skips.
- [ ] Author: the accuracy table picture `class7` (classification evaluation) names GREEN and RED; replace it for
  black-and-white cheat sheets.
- [ ] Not run for lack of data or packages: `ne_chunk` (`maxent_ne_chunker_tab`), `help.upenn_tagset`
  (`tagsets_json`), Brown corpus listings, and the Bokeh demos (`bokeh`, `bokeh_sampledata` not in `genai`).
- [ ] Author: review the drafted time series decks (PDFs in ToPrint).
- [ ] Check with the co-teacher: the replaced topic held the cloud-database and large-data-volume course outcomes, so
  decide whether either of them covers these or they are dropped.
- [ ] Author decides where the compiled PDFs go.

## Open
Critical only, in order. Light cleanup, no major restructuring and no history rewrite (it would break the forks).
- [ ] Notebooks with replaced model names (checked statically, not run): add `reasoning_effort="none"` when next run in
  the cells whose saved output an edit would clear (`pe-chatgpt-adversarial`, the second call in `pe-chatgpt-intro`,
  `langchain_101-2-streamlit_document_search`, `llamaindex_runllama_5_retrieval`).
- [ ] LlamaIndex `OpenAI(...)` constructors with no temperature still send the library default, which these models
  reject without `additional_kwargs={"reasoning_effort": "none"}`; the installed `llama-index-llms-openai` may also not
  know the new model names. Fix and test when those notebooks are next run.
- [ ] Rebuild the other decks that include the changed topic files at their next delivery (41 driver families).
- [ ] `gpt-4o` and `gpt-4.1` shut down on 2027-01-14: none is left in live code; recheck notebook outputs only if re-run.
- [ ] Author: copy the corrected `coep-session-pipeline.md` (under `Code/coding-agents/claudecode/dot_claude/commands/`)
  over the live one in the user `.claude/commands/` folder.
- [ ] `LaTeX/create_seminar_drivers_fixed.sh` has no short name for the last MLCoEP session.
- [ ] Author decides: remove the unused CIFAR-10 copy in `Code/ml/data`; what stays public in `Admin/`.

Standing rule, applied when a deck is next delivered or rebuilt: decks are in theme colour, but the content must not
rely on colour, because cheat sheets stay black and white (rule in the GitHub-level CLAUDE.md; search the deck for
colour words first).
