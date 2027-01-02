# Restarting the deferred NLP lectures

Read this before the `nlp_*.md` checklists: they lag behind what is on disk (state at the time the agents were stopped).

## On disk
- **Topic files in `LaTeX/`:** all are the originals.
- **Unfinished, untested drafts:** `draft_nlp_classification.tex`, `draft_nlp_classification_nltk.tex`,
  `draft_nlp_clustering.tex` (classification and clustering); `draft_nlp_linguistics.tex` (language ambiguity);
  `draft_nlp_pos.tex`, `draft_nlp_pos_nltk.tex` (tagging; `nlp_ner` and `nlp_ner_spacy` were not rewritten).
- **Original copies:** `old_nlp_*.tex`, for appending as `%` comments when a draft is finished.
- **Figure scripts:** `Code/dscoep/nlp_<key>/` for introduction, languageambiguity, textprocessing, taggingner and
  classificationclustering.
- **Pictures in `LaTeX/images/`:** prefixes `nlpintro_`, `ambiguity_`, `textproc_`, `tagging_`, `textclass_`. Not looked at.
- **Text representation:** nothing of its own found.
- **Content files:** unchanged originals. The `\lecturepart` definition still has to be added where a draft uses it
  (see `seminar_dscoep_python_numpyscipy_content.tex`).

## To restart
Start one Sonnet agent per lecture with `DSCoEP_Agent_Brief.md` and the plan section. Tell it to check the script and
draft above against the sources before reusing them, and to work the draft into the topic file.
