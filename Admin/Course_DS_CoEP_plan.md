# DSCoEP session plan (draft for review)

Data Science for third-year Robotics and AI, co-taught. One deck per hour. The syllabus gives each of the author's
three units 6 hours, so the plan has 18.

The Python and language sessions are built from slides that exist in `LaTeX/`. "Slides" counts live frames; the MLCoEP one-hour sessions
sampled run from 45 to 82, so a set well under 45 is marked short and may be enhanced.

## Time series and sensor data

Topics approved by the author (2026-12-25). Written new for third-year beginners (by Opus). No recurrent or other neural networks: they have not been taught.

| Session | Covers | Source |
|---|---|---|
| Time series and sensor data | Sensors, sampling, timestamps, trend, seasonality, noise, plotting with a time index | new; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_SensorData_*` |
| Preparing and exploring | Missing values, resampling, moving averages, exponential smoothing, decomposition, stationarity, differencing, autocorrelation | new; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_PrepareExplore_*` |
| Forecasting | Time-ordered split, naive and seasonal baselines, Holt-Winters, AR, MA, ARIMA with Statsmodels, error measures | new; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_Forecasting_*` |
| Anomaly detection | Thresholds, z-score, rolling statistics, forecast residuals | new; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_AnomalyDetection_*` |
| Features over windows | Window features, frequency features with SciPy, human activity recognition with a simple classifier, split by person | new; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_WindowFeatures_*` |
| Patterns and similarity (one overview session) | Distance between sequences, SAX, the matrix profile as an idea and one library call | new, a few ideas from `matrixprofile_intro`; drafted 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_TimeSeries_PatternSimilarity_*` |

## Data science using Python

Decks built 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_Python_*`.

| Session | Built from | Slides | Fill |
|---|---|---|---|
| NumPy and SciPy | `python_intro_numpy`, `python_intro_scipy` | 66 | full |
| Pandas | `python_intro_pandas` | 65 | full |
| Data munging | `data_preparation_short` | 57 | full |
| Machine learning in Python | `ml_intro_sklearn`, `ml_pipelineexercise`, `ml_sklearn_workflow` (new) | 54 | full |
| Evaluating a model | `ml_evaluation_sklearn` | 44 | check overlap with the co-teacher |
| Plots: static and interactive | `python_plotting`, `python_intro_bokeh` | 48 | full |

## Natural language processing

Decks built 2026-12-25, for the author's review: `Main_Seminar_DSCoEP_NLP_*`.

| Session | Built from | Slides | Fill |
|---|---|---|---|
| Introduction and applications | `nlp_intro` | 80 | full |
| Language and ambiguity | `nlp_linguistics` | 53 | full |
| Processing text | `nlp_processing`, `nlp_processing_nltk` | 60 | full |
| Text representation | `nlp_embedding_overview` | 74 | full |
| Classification and clustering | `nlp_classification`, `nlp_classification_nltk`, `nlp_clustering` | 60 | full |
| Tagging and named entities | `nlp_pos`, `nlp_ner`, `nlp_pos_nltk`, `nlp_ner_spacy` | 81 | full |

## Lecture map: syllabus points to decks
One lecture is one deck: `Main_Seminar_DSCoEP_<deck>_Presentation.tex`. Syllabus points are those of `ds3.jpg`.

### Data science using Python

| Lecture | Syllabus points | Deck |
|---|---|---|
| 0: Python overview | None: given before the syllabus topics (author, 2026-12-29); extra to the unit's hours | `Python_Overview` |
| NumPy and SciPy | Essential packages: NumPy, SciPy (Jupyter: show live) | `Python_NumPySciPy` |
| Pandas | Pandas package | `Python_Pandas` |
| Data munging | Introduction to data munging | `Python_DataMunging` |
| Machine learning in Python | Data pipeline, machine learning in Python | `Python_MachineLearning` |
| Evaluating a model | Machine learning in Python (continued) | `Python_ModelEvaluation` |
| Plots | Matplotlib, interactive visualization (Bokeh) | `Python_Plots` |

Stats models is taught in the time series decks, not here.

### Natural language processing

| Lecture | Syllabus points | Deck |
|---|---|---|
| Introduction and applications | Human language models, processing paradigms (rule-based onwards), applications, machine translation | `NLP_Introduction` |
| Language and ambiguity | Ambiguity: lexical, syntactic, semantic | `NLP_LanguageAmbiguity` |
| Processing text | Phases (pipeline), text representation in computers, encoding schemes | `NLP_TextProcessing` |
| Text representation | Applications: sentiment analysis (word vectors) | `NLP_TextRepresentation` |
| Classification and clustering | Text classification and clustering | `NLP_ClassificationClustering` |
| Tagging and named entities | Named entity recognition | `NLP_TaggingNER` |

The three ambiguity types are named on a slide of `NLP_Introduction` (lexical, pragmatic, syntactic; semantic is not
named as a type), so show it again in the ambiguity lecture.

### Time series and sensor data
No syllabus text: the topics are the ones approved above.

| Lecture | Deck |
|---|---|
| Time series and sensor data | `TimeSeries_SensorData` |
| Preparing and exploring | `TimeSeries_PrepareExplore` |
| Forecasting | `TimeSeries_Forecasting` |
| Anomaly detection | `TimeSeries_AnomalyDetection` |
| Features over windows | `TimeSeries_WindowFeatures` |
| Patterns and similarity | `TimeSeries_PatternSimilarity` |

## In the syllabus, with no slides yet
- Jupyter. Machine translation has a slide in `NLP_Introduction`, no deck of its own.

## To agree with the co-teacher
- They already cover regression, cross-validation, cleaning and clustering: refer to it, do not repeat it.
- Who covers cloud databases and large data volumes, which left with the replaced topic.
