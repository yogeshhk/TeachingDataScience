# Project: cpu-deep-learning

> Status: built: yes | measured: one run on a laptop, old laptop pending | reviewed-by-author: no

Small PyTorch models trained from scratch on a CPU-only machine: a bidirectional LSTM for sentiment and an MLP for
house prices. It shows that training (not only running) a neural network fits an old laptop when the model and the
data are small. Moved here from the FrugalAI repo (originally the AIOOLL repo).

## Problem and scope
- Sentiment: a short product review goes in, a positive or negative score in [0, 1] comes out. Two-layer
  bidirectional LSTM over word ids, trained on 24 inline reviews.
- House price: eight house features go in, a price in lakh rupees comes out. MLP with batch normalisation and Huber
  loss, on the synthetic set also used by `classic-ml`.
- No language model, no network, no GPU. The datasets are teaching sets: the scores show the method only.

## Shape
- `cpudl.py`: the models and training functions (`LSTMClassifier`, `train_lstm_classifier`, `TabularMLP`,
  `train_tabular_mlp`). No UI code.
- `config.yaml`: the choices (CPU threads, epochs, layer sizes, batch size, learning rate, data file).
- `app.py`: the Streamlit page; it only draws and calls the core.
- `environment.yml`: conda environment `cpu-deep-learning` (CPU build of PyTorch) for a fresh machine; the `genai`
  environment also runs it.

## What is in here

| Path | What |
|------|------|
| `cpudl.py` | Both models; `python cpudl.py` trains both |
| `config.yaml` | Threads, epochs, layer sizes, data file |
| `app.py` | Streamlit page: train either model, watch the curves, try the LSTM on a review |
| `data/house_prices.csv` | Copy of the synthetic set from `../classic-ml/data/`, so this folder runs on its own |
| `models/`, `results/` | Written by a run: saved weights and training-curve plots |
| `tests/test_dl.py` | Offline tests |

## Run it
From `Code/cpu-deep-learning/`, in the `genai` conda environment:

```bash
conda run -n genai python cpudl.py                  # train both models, save weights and plots
conda run -n genai streamlit run app.py             # the demo page
```

## Evaluation
The LSTM reports training accuracy per epoch (there is no held-out review set: 24 reviews are too few to split);
the MLP reports test R2 on a held-out fifth of the houses. The tests check shapes, output range, gradient flow,
that training lowers the loss, a final accuracy above 0.7, and a parameter budget for each model.

## Measured resource use
One run, 2026-11-29, on a laptop with a 12th Gen Intel Core i7-1255U (12 logical cores, 16 GB RAM), CPU only,
4 PyTorch threads (`config.yaml`), `python cpudl.py` with the settings in `config.yaml`:

| Model | Training time | Result |
|---|---|---|
| LSTM sentiment (30 epochs, 24 reviews) | 1.9 s | training accuracy 0.750 |
| MLP house prices (100 epochs) | 2.3 s | test R2 0.9354 |

Whole script, including imports, data loading and saving plots: 7.0 s wall time, 566 MB peak working set of the
Python process. One run, not a median. The old laptop (8 GB, CPU only) is still pending.

## Limits
- The LSTM uses `hidden_dim` 48 (about 94,000 parameters) to stay under the test's 100,000 budget; AIOOLL used 64
  (156,961 parameters), which failed that test.
- `TabularMLP` uses batch normalisation: call `model.eval()` before predicting a single row. Training drops a last
  batch of one row for the same reason.

## Tests
From `Code/cpu-deep-learning/`: `conda run -n genai python -m pytest tests -q`. Offline; the slowest test trains
the LSTM for 30 epochs on the CPU.
