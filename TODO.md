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
- [ ] Author decides on the judgement calls on the syllabus gaps (Jupyter,
  machine translation, overlap with the co-teacher). Deck lengths stay: the presenter skips.
- State (2026-12-26): every DSCoEP deck is fact-checked, its slide code run on CPU except the items listed below, and
  its Presentation and CheatSheet compiled. All pages were looked at once.
- [ ] Rebuild the other seminars that share the topic files changed on 2026-12-26 at their next delivery (Python, data
  preparation, NLP, embeddings, spaCy, MLCoEP sessions).
- [ ] Slide code still not run: the GoogleNews vector listing (not approved for download) and the Chennai floods
  Twitter project (`nlp_twittersentiment_nltk`; its tweet data is not available locally).
- [ ] Check with the co-teacher: the replaced topic held the cloud-database and large-data-volume course outcomes, so
  decide whether either of them covers these or they are dropped.
- [ ] Author decides where the compiled PDFs go.

## Open
Critical only, in order. Light cleanup, no major restructuring and no history rewrite (it would break the forks).
- [ ] Notebooks with replaced model names now all set `reasoning_effort="none"` (static edit, saved outputs kept, not
  run). The LlamaIndex series and Workflows notebooks cannot run yet: the `llama-index-llms-openai` in `genai` (0.6.12) stops with "Unknown model"
  for the new names. Needs a package upgrade (ask the author), then a test run.
- [ ] Rebuild the other decks that include the changed topic files at their next delivery (41 driver families).
- [ ] `dnlp_word2vec` (deep NLP workshop): the Vectorization frame refers to `eq:backprop2`, which no frame defines
  (prints "??"); the gradient equation for the input weights seems to be missing.
- [ ] The template's negative `belowskip` makes text after a listing overlap the code box in presentations. Fixed
  locally in `dnlp_gensim_embedding`, `nlp_intro_nltk` and `nlp_twittersentiment_nltk`; check other decks when
  next built.
- [ ] `gpt-4o` and `gpt-4.1` shut down on 2027-01-14: none is left in live code; recheck notebook outputs only if re-run.

Standing rule, applied when a deck is next delivered or rebuilt: decks are in theme colour, but the content must not
rely on colour, because cheat sheets stay black and white (rule in the GitHub-level CLAUDE.md; search the deck for
colour words first).

## AI for Educators talk

- [ ] Author, before 3 January: the deck's length against the time slot.
- [ ] Optional, in a browser: the NEP and curriculum framework PDFs and the NCERT site (they refused automated opening).
  The slide lines match CBSE's account. Web check of 2026-12-26: no rulebook for AI chat tools found on the SCERT
  Maharashtra or school education home pages or in news searches (the full resolutions list was not searched).
