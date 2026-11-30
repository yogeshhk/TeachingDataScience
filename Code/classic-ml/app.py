"""
Classic ML, the Streamlit demo page: spam detection and house price prediction. Run from Code/classic-ml/:

    streamlit run app.py

This page only draws. The work is done by classicml.py (SpamClassifier, HousePricePredictor); the choices are in
config.yaml. No model server and no network are needed.
"""

import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from classicml import SpamClassifier, HousePricePredictor, _data_file  # noqa: E402

warnings.filterwarnings("ignore")

# -- Page config ---------------------------------------------------------------
st.set_page_config(page_title="Classic ML", layout="wide", initial_sidebar_state="expanded")

# -- Style (system fonts only: the page makes no call outside this machine) ---
st.markdown("""
<style>
    .main { background-color: #0f0f14; }
    .stApp { background: linear-gradient(135deg, #0f0f14 0%, #1a1a2e 100%); }
    h1, h2, h3 { font-family: monospace; color: #e8c547; }
    p, div { color: #c8d6e5; }
    .metric-card {
        background: linear-gradient(135deg, #1e1e2e, #252540);
        border: 1px solid #3d3d6b; border-radius: 12px;
        padding: 1.2rem; text-align: center; margin: 0.3rem;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #e8c547; font-family: monospace; }
    .metric-label { font-size: 0.75rem; color: #8899aa; text-transform: uppercase; letter-spacing: 1px; }
    .spam-badge { background: #e74c3c; color: white; padding: 4px 14px; border-radius: 20px;
                  font-weight: 700; font-family: monospace; }
    .ham-badge { background: #2ecc71; color: white; padding: 4px 14px; border-radius: 20px;
                 font-weight: 700; font-family: monospace; }
    .stButton > button {
        background: linear-gradient(135deg, #e8c547, #f39c12);
        color: #0f0f14; font-weight: 700; border: none; border-radius: 8px; font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; padding: 2rem 0 1rem;'>
    <h1 style='font-size:2.5rem; margin:0;'>Classic ML</h1>
    <p style='color:#8899aa; font-family: monospace; margin:0;'>
        scikit-learn · CPU only · fully offline
    </p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def trained_spam() -> SpamClassifier:
    clf = SpamClassifier()
    clf.run()
    return clf


@st.cache_resource(show_spinner=False)
def trained_houses() -> HousePricePredictor:
    pred = HousePricePredictor()
    pred.run()
    return pred


# -- Sidebar -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Navigation")
    module = st.radio("Select Module", [
        "Spam Detector",
        "House Price Predictor",
        "Dataset Explorer",
        "Model Comparison",
    ])
    st.markdown("---")


# =============================================================================
# SPAM DETECTOR
# =============================================================================

if module == "Spam Detector":
    st.markdown("## SMS Spam Detector")
    st.markdown("*TF-IDF + several classifiers; the one with the best test AUC answers*")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Try it")
        user_input = st.text_area("Enter a message to classify:", placeholder="Type any SMS message...", height=120)
        examples = {
            "Spam example": "WINNER! You have been selected to receive a cash prize! Call 08712345678 NOW!",
            "Ham example": "Hey, are you coming to lunch at 1pm? Let me know!",
            "Borderline": "You have 500 reward points expiring. Login to redeem.",
        }
        ex_choice = st.selectbox("Or pick an example:", [""] + list(examples.keys()))
        if ex_choice:
            user_input = examples[ex_choice]

        if st.button("Classify Message", width="stretch"):
            if user_input.strip():
                with st.spinner("Training (first time only) and classifying..."):
                    result = trained_spam().predict(user_input)

                pred = result["prediction"]
                badge = '<span class="spam-badge">SPAM</span>' if pred == "SPAM" else '<span class="ham-badge">HAM</span>'
                st.markdown(f"**Prediction:** {badge}", unsafe_allow_html=True)

                # SpamClassifier.predict() already returns confidence in [0, 1]
                score = result["confidence"]
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=round(score * 100, 1),
                    title={"text": "Spam Probability", "font": {"color": "#c8d6e5"}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#e74c3c" if pred == "SPAM" else "#2ecc71"},
                        "steps": [
                            {"range": [0, 40], "color": "#1e2e1e"},
                            {"range": [40, 70], "color": "#2e2e1e"},
                            {"range": [70, 100], "color": "#2e1e1e"},
                        ]
                    }
                ))
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                  font_color="#c8d6e5", height=250)
                st.plotly_chart(fig, width="stretch")
            else:
                st.warning("Please enter a message first.")

    with col2:
        st.markdown("### Dataset")
        df = pd.read_csv(_data_file("spam"))
        spam_count = (df["label"] == "spam").sum()
        ham_count = (df["label"] == "ham").sum()
        st.markdown(f"""
        <div class='metric-card'><div class='metric-value'>{len(df)}</div><div class='metric-label'>Total Messages</div></div>
        <div class='metric-card'><div class='metric-value'>{spam_count}</div><div class='metric-label'>Spam Messages</div></div>
        <div class='metric-card'><div class='metric-value'>{ham_count}</div><div class='metric-label'>Ham Messages</div></div>
        """, unsafe_allow_html=True)


# =============================================================================
# HOUSE PRICE PREDICTOR
# =============================================================================

elif module == "House Price Predictor":
    st.markdown("## House Price Predictor")
    st.markdown("*Gradient Boosting + Ridge Regression on synthetic data*")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### House details")
        area = st.slider("Area (sq ft)", 400, 3500, 1200, 50)
        bedrooms = st.slider("Bedrooms", 1, 6, 3)
        bathrooms = st.slider("Bathrooms", 1, 4, 2)
        age = st.slider("Age (years)", 0, 50, 10)
        distance = st.slider("Distance from Center (km)", 1.0, 20.0, 5.0, 0.5)
        col_a, col_b = st.columns(2)
        with col_a:
            garage = st.checkbox("Has Garage", value=True)
            garden = st.checkbox("Has Garden", value=True)
        with col_b:
            floor = st.slider("Floor Level", 0, 8, 1)

        if st.button("Predict Price", width="stretch"):
            with st.spinner("Training (first time only) and predicting..."):
                features = {
                    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
                    "age_years": age, "distance_center_km": distance,
                    "has_garage": int(garage), "has_garden": int(garden), "floor_level": floor
                }
                price = trained_houses().predict(features)
            st.success(f"### Predicted Price: Rs {price:.2f} Lakh")
            st.markdown(f"*about Rs {price * 100000:,.0f}*")

    with col2:
        st.markdown("### Price distribution")
        df = pd.read_csv(_data_file("houses"))
        fig = px.histogram(df, x="price_lakh", nbins=20, title="House Price Distribution",
                           color_discrete_sequence=["#e8c547"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
                          font_color="#c8d6e5", height=300)
        st.plotly_chart(fig, width="stretch")

        fig2 = px.scatter(df, x="area_sqft", y="price_lakh", color="bedrooms", size="bathrooms",
                          title="Area vs Price (shade: bedrooms, size: bathrooms)",
                          color_continuous_scale="Viridis")
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
                           font_color="#c8d6e5", height=300)
        st.plotly_chart(fig2, width="stretch")


# =============================================================================
# DATASET EXPLORER
# =============================================================================

elif module == "Dataset Explorer":
    st.markdown("## Dataset Explorer")
    dataset = st.selectbox("Choose dataset", ["SMS Spam", "House Prices"])

    if dataset == "SMS Spam":
        df = pd.read_csv(_data_file("spam"))
        df["length"] = df["text"].str.len()
        df["word_count"] = df["text"].str.split().str.len()
    else:
        df = pd.read_csv(_data_file("houses"))

    st.dataframe(df, width="stretch")
    col1, col2 = st.columns(2)
    with col1:
        st.code(f"{df.shape[0]} rows x {df.shape[1]} columns")
        st.dataframe(df.describe().round(3))
    with col2:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, color_continuous_scale="RdYlGn", title="Correlation Matrix", aspect="auto",
                            text_auto=".2f")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#c8d6e5", height=400)
            st.plotly_chart(fig, width="stretch")


# =============================================================================
# MODEL COMPARISON (numbers from a run on this machine, never typed in)
# =============================================================================

elif module == "Model Comparison":
    st.markdown("## Algorithm Comparison")
    st.markdown("*Scores and training times from a run of SpamClassifier on this machine, just now*")

    with st.spinner("Training every algorithm (first time only)..."):
        df_comp = trained_spam().summary()

    fig = make_subplots(rows=1, cols=2, subplot_titles=["AUC-ROC Score", "Training Time in seconds (log scale)"])
    fig.add_trace(go.Bar(x=df_comp["Algorithm"], y=df_comp["AUC-ROC"], name="AUC-ROC",
                         text=df_comp["AUC-ROC"].round(3)), row=1, col=1)
    fig.add_trace(go.Bar(x=df_comp["Algorithm"], y=df_comp["Train Time (s)"], name="Train Time",
                         text=df_comp["Train Time (s)"].round(3)), row=1, col=2)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.3)",
                      font_color="#c8d6e5", showlegend=False, height=400)
    fig.update_yaxes(type="log", row=1, col=2)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df_comp.round(4), width="stretch")
