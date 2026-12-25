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
- [ ] Deck review, flow slips and judgement calls still open (list in `DSCoEP_review.md` beside the repos): MLCoEP
  pointers in the pipeline exercise, "Next, we walk one dataset" in data preparation, a few stale cross-references,
  duplicate frames, typos, deck lengths, frame order in model evaluation.
- [ ] Not run for lack of data or packages: `ne_chunk` (`maxent_ne_chunker_tab`), `help.upenn_tagset`
  (`tagsets_json`), Brown corpus listings, and the Bokeh demos (`bokeh`, `bokeh_sampledata` not in `genai`).
- [ ] `Code/mlcoep/sessions/session08_feature_selection/try_it_yourself.py` still selects features on all rows
  (same leak as the one fixed in the pipeline script).
- [ ] Author: review the drafted time series decks (PDFs in ToPrint).
- [ ] Check with the co-teacher: the replaced topic held the cloud-database and large-data-volume course outcomes, so
  decide whether either of them covers these or they are dropped.
- [ ] Author decides where the compiled PDFs go.

## Open
Critical only, in order. Light cleanup, no major restructuring and no history rewrite (it would break the forks).
- [ ] Look over the notebooks whose model names were replaced on 2026-12-25: they have not been run (no live API calls).
- [ ] Rebuild the other decks that include the changed topic files at their next delivery (41 driver families).
- [ ] `gpt-4o` and `gpt-4.1` shut down on 2027-01-14: none is left in live code; recheck notebook outputs only if re-run.
- [ ] `AUTHORING.md` points to MLCoEP session drivers in `LaTeX/_retired/`, which is missing: restore them or fix the text.
- [ ] Author decides: remove the unused CIFAR-10 copy in `Code/ml/data`; what stays public in `Admin/`.

Standing rule, applied when a deck is next delivered or rebuilt: decks are in theme colour, but the content must not
rely on colour, because cheat sheets stay black and white (rule in the GitHub-level CLAUDE.md; search the deck for
colour words first).
