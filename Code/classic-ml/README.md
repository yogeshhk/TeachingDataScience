# Project: classic-ml

> Status: built: yes | measured: one run on a laptop, old laptop pending | reviewed-by-author: no

Classical machine learning with scikit-learn on a CPU-only machine: spam detection and house price regression,
each comparing a few algorithms. It shows how much a plain, well-validated model does before any language model is
needed. Moved here from the FrugalAI repo (originally the AIOOLL repo).

## Problem and scope
- Spam detection: an SMS goes in, SPAM or HAM and a confidence in [0, 1] come out. TF-IDF features with Naive Bayes,
  Logistic Regression, Linear SVM and Random Forest; the one with the best test AUC is kept.
- House price: eight house features go in, a price in lakh rupees comes out. Ridge Regression and Gradient Boosting,
  with derived features (total rooms, amenity score, age band).
- No language model, no network. Both datasets are tiny teaching sets (see [data/README.md](data/README.md)), so the
  scores show the method, not a production spam filter.

## Shape
- `classicml.py`: the two core classes, `SpamClassifier` and `HousePricePredictor`. No UI code.
- `config.yaml`: the choices (data files, test split, cross-validation folds, seed).
- `app.py`: the Streamlit page; it only draws and calls the core.
- `environment.yml`: conda environment `classic-ml` for a fresh machine; the `genai` environment also runs it.

## What is in here

| Path | What |
|------|------|
| `classicml.py` | Both tasks; `python classicml.py` trains and compares everything |
| `config.yaml` | Data files, split, folds, seed |
| `app.py` | Streamlit page: try a message, price a house, explore the data, compare the algorithms |
| `data/` | `sms_spam.csv` (a small subset of the SMS Spam Collection), `house_prices.csv` (synthetic) |
| `models/`, `results/` | Written by a run: the saved best models and the comparison plots |
| `tests/test_ml.py` | Offline tests |

## Run it
From `Code/classic-ml/`, in the `genai` conda environment:

```bash
conda run -n genai python classicml.py              # train, compare, save models and plots
conda run -n genai streamlit run app.py             # the demo page
```

## Evaluation
`SpamClassifier` reports test AUC-ROC and cross-validated F1 per algorithm; `HousePricePredictor` reports test R2,
RMSE, MAE and cross-validated R2. The tests hold real bars: best AUC above 0.90, best CV F1 above 0.55, R2 above 0.7
for both regressors, and a larger, newer house must cost more than a small old one. The Model Comparison page shows the
scores and training times of a run on the machine in front of you, never typed-in numbers.

## Measured resource use
One run, 2026-11-29, on a laptop with a 12th Gen Intel Core i7-1255U (12 logical cores, 16 GB RAM), CPU only,
`python classicml.py` with the settings in `config.yaml`: the whole script (both tasks, all algorithms,
cross-validation, saving models and plots) took 2.3 s wall time with a 198 MB peak working set of the Python
process. The slowest single fit was Random Forest on the spam set, 0.113 s. One run, not a median. The old laptop
(8 GB, CPU only) is still pending.

## Limits
- The spam set has a few dozen messages and the house set is synthetic: high scores here say little about real data.
- The house price model knows nothing about any real city or market.

## Tests
From `Code/classic-ml/`: `conda run -n genai python -m pytest tests -q`. Fully offline; each test trains the
small models in seconds.
