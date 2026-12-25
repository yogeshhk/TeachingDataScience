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
- [ ] Decide: replace the Boston house price data in `ml_evaluation_sklearn` (removed from scikit-learn over an ethical
  problem in one column). Suggested: `fetch_california_housing`; the printed outputs on the slides change with it.
- [ ] Decide: replace the retired Basemap code in `python_plotting` (the Mercator slide now shows a drawn graticule).
- [ ] Two more slips seen, not changed: "looking only at the positives" should say negatives ("Why Plot (1 - Specificity)?",
  `ml_evaluation_sklearn`); doubled quotes in the `gender_features` listing (`nlp_classification_nltk`).
- [ ] Author: send the approval mail for replacing the unit (draft is outside the repo), with the syllabus PDF.
- [ ] Review the draft session plan, `Admin/Course_DS_CoEP_plan.md`.
- [ ] Author: review the drafted time series decks (PDFs in ToPrint).
- [ ] Check with the co-teacher: the replaced topic held the cloud-database and large-data-volume course outcomes, so
  decide whether either of them covers these or they are dropped.
- [ ] Author decides where the compiled PDFs go.

## Open
Critical only, in order. Light cleanup, no major restructuring and no history rewrite (it would break the forks).
- [ ] Look over the notebooks whose model names were replaced on 2026-12-25: they have not been run (no live API calls).
- [ ] Decide: rewrite or unhook `llm_finetuning_openai`. OpenAI self-serve fine-tuning is closed, so
  `Code/fine-tuning/llm_Tutorial_RAG_and_fine_tuneing_Kimothi.ipynb` (old SDK too) has the same question.
- [ ] Rebuild the other decks that include the changed topic files at their next delivery (41 driver families).
- [ ] `gpt-4o` and `gpt-4.1` shut down on 2027-01-14: none is left in live code; recheck notebook outputs only if re-run.
- [ ] `AUTHORING.md` points to MLCoEP session drivers in `LaTeX/_retired/`, which is missing: restore them or fix the text.
- [ ] Author decides: remove the unused CIFAR-10 copy in `Code/ml/data`; what stays public in `Admin/`.

Standing rule, applied when a deck is next delivered or rebuilt: decks are in theme colour, but the content must not
rely on colour, because cheat sheets stay black and white (rule in the GitHub-level CLAUDE.md; search the deck for
colour words first).
