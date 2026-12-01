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
table gives the licence stated by each upstream source, and "to verify" where the source could not be found or read.
File names stay as they are so the credit stays visible.

| Author or source (from the file name) | Folder | Notebooks | Licence |
|---|---|---|---|
| Susan Li (`SusanLi`) | classic, deep | `*_SusanLi.ipynb`: preprocessing, classification, NER, topic models, summarisation, attention, Keras sentiment | **no licence stated, so not kept in this public repo; get it from the source**: [susanli2016/NLP-with-Python](https://github.com/susanli2016/NLP-with-Python) and her other repositories carry no licence |
| laxmimerit (KGP Talkie) | classic, deep | `*laxmimerit*`: spaCy tutorials, real-time sentiment, word embeddings | **no licence stated, so not kept in this public repo; get it from the source**: [laxmimerit on GitHub](https://github.com/laxmimerit), for example [NLP-Tutorial-8 (spaCy sentiment)](https://github.com/laxmimerit/NLP-Tutorial-8---Sentiment-Classification-using-SpaCy-for-IMDB-and-Amazon-Review-Dataset) |
| Leon van Bokhorst | classic | `nlp_onehottext_*`, `nlp_tfidf_*` | **no licence stated, so not kept in this public repo; get it from the source**: [leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning](https://github.com/leonvanbokhorst/NoteBooks-Statistics-and-MachineLearning) |
| Damir Cavar | classic | `nlp_WordNet and NLTK_DamirCavr.ipynb` | CC BY-SA 4.0, share-alike (stated in the notebook); the code in [dcavar/python-tutorial-for-ipython](https://github.com/dcavar/python-tutorial-for-ipython) is Apache 2.0 |
| Kaggle tutorials | classic | `nlp_Kaggle_*`: BERT, NLTK, spaCy, knowledge graphs | to verify (the Kaggle notebook pages were not identified; each public Kaggle notebook shows its own licence) |
| sanikamal | classic | `nlp_sanikamal_*` | to verify (not found in [sanikamal/nlp-atoz](https://github.com/sanikamal/nlp-atoz), which is MIT) |
| nishk23 | classic | `nlp_spacy_nishk23_*` | **no licence stated, so not kept in this public repo; get it from the source**: [nishk23/spaCy-Custom-NER-creation](https://github.com/nishk23/spaCy-Custom-NER-creation) |
| finalepoch | classic | `nlp_finalepoch_*` | to verify ([Kaggle notebook](https://www.kaggle.com/finalepoch/medical-ner), page not readable by script) |
| PyData London 2018 talk by Carsten van Weelden | classic | `nlp_lstm_sequence_labeling_pydata_london.ipynb` | **no licence stated, so not kept in this public repo; get it from the source**: [cvanweelden/sequence_labeling_example](https://github.com/cvanweelden/sequence_labeling_example) |
| Udemy courses | classic | `nlp_udemy_*` | to verify (course not identified) |
| Udacity Nanodegree | classic | `nlp_classification_MoviewReviews_NanoDegree.ipynb` | to verify (course repository not identified) |
| mohamemedterry | classic | `rasa_nlp_for_ml_mohamemedterry.ipynb` | to verify (no GitHub account of that name) |
| Not named in the file | classic, deep | the remaining notebooks (PyTorch tutorials, spaCy intros, `graph_*`, `GMG_MAAI_*`); source to identify | to verify |
| spaCy scripts | spacy | named in each script (`briggs_*`, `nichite_*`, `ai4bharat_*`) | to verify |

Licences were checked against the upstream repositories on 2026-11-30. "No licence stated" means the author keeps all
rights by default: the notebooks may be read and linked to, but copying or adapting them needs the author's
permission. The CC BY-SA notebook requires any adapted version to be shared under the same licence.

## Tests

`test_notebooks_syntax.py` checks, without running anything, that every code cell of every notebook in `classic/`,
`deep/` and `spacy/` compiles (after IPython magics and shell lines are removed) and that every script byte-compiles.
One notebook is listed in its `XFAIL` dictionary with a reason (lines broken by hard wrapping). The two Python 2
notebooks in `classic/` (`nlp_classification_word2vec-sentiment`, `nlp_spacy_modern_nlp_in_python`) were ported to
Python 3 on 2026-11-30 (print calls, `iteritems`, tuple-unpacking lambdas); their old library calls may still fail when
run. From the repo's `Code/` folder:

```bash
conda run -n genai python -m pytest nlp -q
```
