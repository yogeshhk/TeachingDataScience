# Natural Language Processing (NLP)

Notebooks and scripts for NLP, in learning order:

1. [`classic/`](classic/): text preprocessing, bag of words and TF-IDF, classic classifiers (Naive Bayes, SVM,
   XGBoost), word2vec and Doc2Vec, topic models (LDA), NER with NLTK, CRF and spaCy, summarisation, Rasa intent
   classification, a first BERT notebook.
2. [`deep/`](deep/): word embeddings, sequence models in PyTorch, seq2seq translation, attention, BiLSTM-CRF NER,
   Keras sentiment; the `graph_*` notebooks build knowledge graphs and run information extraction from text.
3. [`spacy/`](spacy/): spaCy pipelines as scripts: NER with transformers, custom medical NER, batch processing, and
   Hindi and Marathi training configs (AI4Bharat Naamapadam data).

Many notebooks use older library APIs. Import lines that fail outright on current libraries were updated (for
example `sklearn.grid_search` to `sklearn.model_selection`, `sklearn.externals.joblib` to `joblib`); imports with no
drop-in replacement (`keras.preprocessing.text`, `gensim.models.wrappers`) carry a `# NOTE:` comment. The one
TensorFlow 1 notebook, `classic/nlp_lstm_sequence_labeling_pydata_london.ipynb`, now opens with a note that it needs
TensorFlow 1 and is kept for reference. Transformer-era NLP (LLMs, RAG) is in `../langchain/`, `../llamaindex/` and
`../rag/`.

## Attribution

Most notebooks are other authors' teaching material, kept here for study. The author is taken from the file name; the
licence of each source has not been checked yet (to verify before reuse beyond study). File names stay as they are so
the credit stays visible.

| Author or source (from the file name) | Folder | Notebooks |
|---|---|---|
| Susan Li (`SusanLi`) | classic, deep | `*_SusanLi.ipynb`: preprocessing, classification, NER, topic models, summarisation, attention, Keras sentiment |
| laxmimerit (KGP Talkie) | classic, deep | `*laxmimerit*`: spaCy tutorials, real-time sentiment, word embeddings |
| Leon van Bokhorst | classic | `nlp_onehottext_*`, `nlp_tfidf_*` |
| Damir Cavar | classic | `nlp_WordNet and NLTK_DamirCavr.ipynb` |
| Kaggle tutorials | classic | `nlp_Kaggle_*`: BERT, NLTK, spaCy, knowledge graphs |
| sanikamal, nishk23, finalepoch | classic | `nlp_sanikamal_*`, `nlp_spacy_nishk23_*`, `nlp_finalepoch_*` |
| PyData London talk | classic | `nlp_lstm_sequence_labeling_pydata_london.ipynb` |
| Udemy courses | classic | `nlp_udemy_*` |
| Udacity Nanodegree | classic | `nlp_classification_MoviewReviews_NanoDegree.ipynb` |
| mohamemedterry | classic | `rasa_nlp_for_ml_mohamemedterry.ipynb` |
| Not named in the file | classic, deep | the remaining notebooks (PyTorch tutorials, spaCy intros, `graph_*`, `GMG_MAAI_*`); source to identify |
| spaCy scripts | spacy | named in each script (`briggs_*`, `nichite_*`, `ai4bharat_*`) |

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook in `classic/`,
`deep/` and `spacy/` compiles (after IPython magics and shell lines are removed) and that every script byte-compiles.
Three notebooks are listed in its `XFAIL` dictionary with a reason (two in Python 2, one with lines broken by
hard wrapping). From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest nlp -q
```
