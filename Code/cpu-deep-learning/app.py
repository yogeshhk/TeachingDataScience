"""
CPU deep learning, the Streamlit demo page: train a small PyTorch model on this CPU and watch the curves.
Run from Code/cpu-deep-learning/:

    streamlit run app.py

This page only draws. The work is done by cpudl.py; the choices are in config.yaml. No model server and no network
are needed.
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st  # noqa: E402

import plotly.graph_objects as go  # noqa: E402
import torch  # noqa: E402

from cpudl import (MODELS_DIR, SETTINGS, LSTMClassifier, SentimentDataset, train_lstm_classifier,  # noqa: E402
                   train_tabular_mlp)

st.set_page_config(page_title="CPU deep learning", layout="wide")

st.markdown("""
<style>
    .stApp { background: #12001f; }
    h1, h2, h3 { color: #ce93d8; font-family: 'Courier New', monospace; }
    .stButton > button { background: #6a1b9a; color: white; border-radius: 6px; }
    .stProgress > div > div > div { background: #ce93d8; }
</style>
""", unsafe_allow_html=True)

st.markdown("## Deep learning on a CPU (PyTorch)")
st.markdown(f"*PyTorch {torch.__version__} | Device: CPU | Threads: {torch.get_num_threads()}*")

with st.sidebar:
    st.markdown("### Configuration")
    model_type = st.radio("Model", ["LSTM Classifier", "Tabular MLP"])
    default_epochs = SETTINGS["lstm" if model_type == "LSTM Classifier" else "mlp"]["epochs"]
    epochs = st.slider("Epochs", 10, 200, int(default_epochs))
    st.caption("Layer sizes, batch size and learning rate are in config.yaml.")
    st.markdown("---")

st.markdown(f"### Model: {model_type}")

if model_type == "LSTM Classifier":
    dataset = SentimentDataset()
    model = LSTMClassifier(vocab_size=len(dataset.vocab))
    n_params = sum(p.numel() for p in model.parameters())
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"""
        **Architecture:**
        ```
        Embedding(vocab, {SETTINGS['lstm']['embed_dim']})
            |
        Bidirectional LSTM, two layers ({SETTINGS['lstm']['hidden_dim']} per direction)
            |
        Concat[forward, backward]
            |
        Linear -> 32 + ReLU, Dropout
            |
        Linear(32 -> 1) + Sigmoid
        ```
        """)
    with col2:
        st.markdown(f"""
        **Task:** Sentiment classification (positive or negative)
        **Dataset:** {len(dataset)} product reviews
        **Vocab size:** {len(dataset.vocab)} tokens
        **Max length:** {dataset.max_len} tokens
        **Parameters:** {n_params:,}

        **Why bidirectional?**
        Each word is read with both its preceding and its following context.
        """)
else:
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("""
        **Architecture:**
        ```
        Input(8 features)
            |
        Linear(8 -> 128) + BatchNorm + ReLU, Dropout(0.2)
            |
        Linear(128 -> 64) + BatchNorm + ReLU, Dropout(0.2)
            |
        Linear(64 -> 32) + ReLU
            |
        Linear(32 -> 1) [price output]
        ```
        """)
    with col2:
        st.markdown("""
        **Task:** House price regression (synthetic data)
        **Features:** 8 (area, bedrooms, age, distance...)
        **Loss:** Huber loss (robust to outliers)
        **Optimizer:** AdamW with weight decay

        **Why BatchNorm?**
        It normalises layer inputs, which steadies training on tabular data.
        """)

if st.button("Train Model", width="stretch"):
    with st.spinner(f"Training {model_type} on CPU..."):
        t0 = time.time()
        if model_type == "LSTM Classifier":
            result = train_lstm_classifier(epochs=epochs)
            metric_label, metric_key = "Accuracy", "accuracy"
        else:
            result = train_tabular_mlp(epochs=epochs)
            metric_label, metric_key = "Val Loss", "val_loss"
        history = result["history"]
    elapsed = time.time() - t0
    st.success(f"Training complete in {elapsed:.1f}s on this machine")

    fig = go.Figure()
    fig.add_trace(go.Scatter(y=history["loss"], name="Train Loss (solid)", line=dict(color="#ce93d8", width=2)))
    fig.add_trace(go.Scatter(y=history[metric_key], name=f"{metric_label} (dashed)",
                             line=dict(color="#80cbc4", width=2, dash="dash"), yaxis="y2"))
    fig.update_layout(
        title=f"{model_type}, training curves",
        xaxis_title="Epoch", yaxis_title="Loss",
        yaxis2=dict(title=metric_label, overlaying="y", side="right"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
        font_color="#ce93d8", legend=dict(font=dict(color="#e1bee7")), height=400
    )
    st.plotly_chart(fig, width="stretch")

    col1, col2, col3 = st.columns(3)
    col1.metric("Final Loss", f"{history['loss'][-1]:.4f}")
    if model_type == "LSTM Classifier":
        col2.metric("Final Accuracy", f"{history['accuracy'][-1]:.1%}")
    else:
        col2.metric("Test R2", f"{result['r2']:.4f}")
    col3.metric("Training Time", f"{elapsed:.1f}s")

# Inference with the last saved LSTM, outside the button so typing a review does not retrain
if model_type == "LSTM Classifier" and (MODELS_DIR / "lstm_classifier.pt").is_file():
    st.markdown("### Try the last trained LSTM")
    dataset = SentimentDataset()
    model = LSTMClassifier(vocab_size=len(dataset.vocab))
    model.load_state_dict(torch.load(MODELS_DIR / "lstm_classifier.pt", map_location="cpu"))
    model.eval()
    test_text = st.text_input("Test a review:", "This product is absolutely amazing!")
    if test_text:
        x = torch.tensor([dataset.encode(test_text)], dtype=torch.long)
        with torch.no_grad():
            prob = model(x).item()
        st.metric("Sentiment", "Positive" if prob > 0.5 else "Negative", delta=f"score: {prob:.2%}")
