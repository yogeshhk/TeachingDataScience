# TODO: TeachingDataScience

Focus: live repo for 2027 (the DSCoEP course and ML/AI lectures).

## DSCoEP: Data Science for third-year Robotics and AI

Co-taught. About one hour a week, 18 hours in all (6 per topic, as the syllabus gives), one deck per hour. Syllabus: the
author's Desktop, `ds1.jpg` (scheme), `ds2.jpg` (co-teacher), `ds3.jpg` (author).

The co-teacher covers: introduction to data science and statistics, predictive modelling and machine learning, data
mining. The author covers: frameworks and visualisation, data science using Python, natural language processing.

- **Time series and sensor data** replaces the MapReduce-led topic: it helps students in their projects and the author
  has worked in the domain.
- Deck lengths stay: the presenter skips. No material is added for the other syllabus gaps.

## DSCoEP rebuild
Plan: `DSCoEP_Upgrade_Report.md` ("Decisions" wins). Agent brief: `DSCoEP_Agent_Brief.md`.
- [ ] Author: review the Pandas, Data Munging, Machine Learning, Model Evaluation and Plots decks.
- [ ] Model Evaluation cheat sheet: one column is 25 percent empty (target 20).
- [ ] Before teaching Plots: `genai` Seaborn 0.12.2 numbers only the first heatmap row; decide on an upgrade.
- [ ] NLP lectures, deferred until the author asks. Read `_progress/RESTART_NLP.md` first.
- [ ] After the NLP lectures: delete `DSCoEP_Agent_Brief.md` and `_progress/`.
- [ ] Other courses that share the rebuilt topic files have new slides and were not all built (MLCoEP sessions 3, 4
  and 7 among them; the session 4 machine-log data no longer matches its deck). Check each when it is next taught.

## Open
Critical only, in order. Light cleanup, no major restructuring and no history rewrite (it would break the forks).

- [ ] `gpt-4o` and `gpt-4.1` shut down on 2027-01-14: none is left in live code; recheck notebook outputs only if re-run.

Standing rule, applied when a deck is next delivered or rebuilt: decks are in theme colour, but the content must not
rely on colour, because cheat sheets stay black and white (rule in the GitHub-level `CLAUDE.md`; search the deck for
colour words first).

Compiled PDFs: the delivery folder is set in the GitHub-level `CLAUDE.md`.
