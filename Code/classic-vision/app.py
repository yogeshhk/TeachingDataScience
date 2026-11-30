"""
Classic vision, the Streamlit demo page: face detection, motion detection and image analysis with OpenCV.
Run from Code/classic-vision/:

    streamlit run app.py

This page only draws. The work is done by classicvision.py; the choices are in config.yaml. No model server, no
download and no network are needed.
"""

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from classicvision import SETTINGS, HaarFaceDetector, ImageAnalyzer, MotionDetector  # noqa: E402

st.set_page_config(page_title="Classic vision", layout="wide")

st.markdown("""
<style>
    .stApp { background: #0a1628; }
    h1, h2, h3 { color: #4fc3f7; font-family: monospace; }
    .cv-metric { background: #0d2137; border: 1px solid #1565c0; border-radius: 8px; padding: 1rem; text-align: center; }
    .cv-value { font-size: 1.8rem; color: #4fc3f7; font-weight: bold; font-family: monospace; }
    .cv-label { font-size: 0.7rem; color: #546e7a; text-transform: uppercase; letter-spacing: 1px; }
    .stButton > button { background: #1565c0; color: white; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

st.markdown("## Computer vision with classical CPU methods")
st.markdown("*Haar cascades and background subtraction. No deep learning, no GPU.*")

with st.sidebar:
    st.markdown("### Module")
    module = st.radio("Module", ["Face Detection", "Motion Detection", "Image Analysis"],
                      label_visibility="collapsed")
    st.markdown("---")
    st.markdown("""
    **Methods**
    - Haar cascade (bundled with OpenCV)
    - MOG2 background subtractor
    - Canny edge detector
    - Laplacian sharpness
    """)


def metric(col, value, label):
    col.markdown(f'<div class="cv-metric"><div class="cv-value">{value}</div>'
                 f'<div class="cv-label">{label}</div></div>', unsafe_allow_html=True)


# -- FACE DETECTION --------------------------------------------------------------
if module == "Face Detection":
    st.markdown("### Haar cascade face detection")
    face = SETTINGS["face"]

    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown(f"""
        Haar cascades slide a window over the image at several sizes. The cascade rejects non-face regions early,
        which makes it fast on a CPU. Proposed by Viola and Jones (2001).

        - Scale factor: {face['scale_factor']}
        - Min neighbours: {face['min_neighbors']} (higher means fewer false faces)
        - Min face size: {face['min_size']} x {face['min_size']} pixels
        """)
    with col2:
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        use_synthetic = st.checkbox("Use synthetic test image", value=uploaded is None)

    if st.button("Detect Faces", width="stretch"):
        try:
            detector = HaarFaceDetector()
            if uploaded and not use_synthetic:
                img = cv2.imdecode(np.asarray(bytearray(uploaded.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
            else:
                img = np.ones((480, 640, 3), dtype=np.uint8) * 190
                cv2.ellipse(img, (200, 200), (70, 90), 0, 0, 360, (210, 180, 160), -1)
                cv2.circle(img, (175, 185), 12, (60, 40, 30), -1)
                cv2.circle(img, (225, 185), 12, (60, 40, 30), -1)
                cv2.ellipse(img, (450, 220), (60, 75), 0, 0, 360, (205, 175, 155), -1)
                cv2.circle(img, (430, 208), 10, (50, 35, 25), -1)
                cv2.circle(img, (470, 208), 10, (50, 35, 25), -1)
                st.info("Synthetic face-like shapes: Haar cascades find real photos far more reliably.")

            t0 = time.time()
            faces, eyes = detector.detect(img)
            elapsed_ms = max((time.time() - t0) * 1000, 0.001)
            annotated = detector.annotate(img, faces, eyes)

            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width="stretch")
            c2.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Detected ({len(faces)} faces)",
                     width="stretch")

            mc1, mc2, mc3 = st.columns(3)
            metric(mc1, len(faces), "Faces Found")
            metric(mc2, f"{elapsed_ms:.0f}ms", "Detection Time, this machine")
            metric(mc3, f"{1000 / elapsed_ms:.0f}", "Est. FPS, this machine")
        except FileNotFoundError as e:
            st.error(f"Haar cascade not found: {e}")


# -- MOTION DETECTION ------------------------------------------------------------
elif module == "Motion Detection":
    st.markdown("### Motion detection, MOG2 background subtraction")
    st.markdown("""
    **MOG2 (Mixture of Gaussians):** each pixel's background is a mixture of Gaussians. Pixels that deviate from
    the learned background are flagged as foreground (motion). Shadows are detected and filtered out.
    """)

    n_frames = st.slider("Simulation frames", 30, 100, 60)
    threshold = SETTINGS["motion"]["motion_ratio"]

    if st.button("Run Motion Simulation", width="stretch"):
        with st.spinner("Simulating video sequence..."):
            detector = MotionDetector()
            events = detector.simulate_video(n_frames=n_frames)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[e["frame"] for e in events], y=[e["motion_ratio"] for e in events],
                                 fill="tozeroy", line=dict(color="#e74c3c", width=2), name="Motion Intensity"))
        fig.add_hline(y=threshold, line_dash="dash", line_color="#f39c12", annotation_text="Motion threshold (dashed)")
        fig.update_layout(title="Motion intensity over time", xaxis_title="Frame", yaxis_title="Motion Area Ratio",
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.2)",
                          font_color="#b0bec5", height=350)
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        c1.metric("Frames Processed", n_frames)
        c2.metric("Motion Frames", sum(1 for e in events if e["motion_ratio"] > threshold))
        c3.metric("Motion Events", len(detector.motion_events))


# -- IMAGE ANALYSIS --------------------------------------------------------------
elif module == "Image Analysis":
    st.markdown("### Classical image analysis")
    uploaded = st.file_uploader("Upload image for analysis", type=["jpg", "jpeg", "png"])

    if st.button("Analyze", width="stretch"):
        analyzer = ImageAnalyzer()
        if uploaded:
            img = cv2.imdecode(np.asarray(bytearray(uploaded.read()), dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            img = np.zeros((300, 400, 3), dtype=np.uint8)
            cv2.rectangle(img, (50, 50), (150, 150), (100, 200, 100), -1)
            cv2.circle(img, (300, 150), 80, (200, 100, 100), -1)
            cv2.line(img, (0, 200), (400, 200), (200, 200, 50), 3)
            img = cv2.GaussianBlur(img, (3, 3), 0)
            st.info("Using synthetic test image")

        analysis = analyzer.analyze(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        edges = cv2.Canny(gray, analyzer.cfg["canny_low"], analyzer.cfg["canny_high"])
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()

        c1, c2 = st.columns(2)
        c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original")
        c2.image(edges, caption="Canny Edges")

        fig = px.bar(x=list(range(256)), y=hist.tolist(), title="Grayscale Histogram",
                     labels={"x": "Pixel Intensity", "y": "Count"}, color_discrete_sequence=["#4fc3f7"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#b0bec5", height=280)
        st.plotly_chart(fig, width="stretch")

        cols = st.columns(3)
        cols[0].metric("Brightness", f"{analysis['mean_brightness']:.0f}/255")
        cols[1].metric("Sharpness", f"{analysis['sharpness_score']:.0f}",
                       delta="Blurry" if analysis["is_blurry"] else "Sharp")
        cols[2].metric("Contours", analysis["contour_count"])
        st.json({k: (list(v) if isinstance(v, tuple) else v) for k, v in analysis.items()})
