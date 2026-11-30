"""
Classic vision: computer vision with OpenCV on a CPU-only machine, no deep learning.
=====================================================================================
  1. Face detection:   Haar cascades
  2. Motion detection: MOG2 background subtraction
  3. Image analysis:   histogram, Canny edges, Laplacian sharpness, contours

The choices (detector settings, thresholds) are in config.yaml next to this file.
CPU only, no CUDA, no network. Run: python classicvision.py
"""

import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")   # files only, no window: works on a headless machine
import matplotlib.pyplot as plt

import cv2
import yaml
from loguru import logger

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

FACE_CASCADE_PATH = MODELS_DIR / "haarcascade_frontalface_default.xml"
EYE_CASCADE_PATH = MODELS_DIR / "haarcascade_eye.xml"

DEFAULTS = {
    "face": {"scale_factor": 1.1, "min_neighbors": 5, "min_size": 30},
    "motion": {"history": 500, "var_threshold": 16.0, "min_area": 500, "motion_ratio": 0.01},
    "image": {"blur_threshold": 100.0, "canny_low": 50, "canny_high": 150},
}


def load_settings(path: Path = ROOT / "config.yaml") -> dict:
    """config.yaml as a dict of sections; a missing file or key falls back to DEFAULTS."""
    data = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else None) or {}
    return {section: {**values, **(data.get(section) or {})} for section, values in DEFAULTS.items()}


SETTINGS = load_settings()


def _cascade(name: str, local: Path):
    """A cascade from models/ if a copy is there, else the one bundled with OpenCV; None if neither exists."""
    for path in (local, Path(cv2.data.haarcascades) / name):
        if path.is_file():
            return cv2.CascadeClassifier(str(path))
    return None


# =============================================================================
# 1. FACE DETECTOR
# =============================================================================

class HaarFaceDetector:
    """
    Face detector using OpenCV Haar cascades (Viola and Jones). Haar cascades pre-date deep learning but are
    fast on a CPU for frontal faces. The cascade files ship with OpenCV; a copy in models/ wins if present.
    """

    def __init__(self, settings: dict = None):
        self.cfg = (settings or SETTINGS)["face"]
        self.face_cascade = _cascade("haarcascade_frontalface_default.xml", FACE_CASCADE_PATH)
        if self.face_cascade is None:
            raise FileNotFoundError("Haar cascade XML not found in models/ or in the OpenCV install")
        self.eye_cascade = _cascade("haarcascade_eye.xml", EYE_CASCADE_PATH)
        logger.info("HaarFaceDetector initialized")

    def detect(self, image: np.ndarray) -> tuple[list, list]:
        """
        Detect faces and eyes in an image.
        Returns: (faces, eyes) as lists of (x, y, w, h) tuples.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        gray = cv2.equalizeHist(gray)  # improve contrast

        size = int(self.cfg["min_size"])
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.cfg["scale_factor"],
            minNeighbors=self.cfg["min_neighbors"],
            minSize=(size, size),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        faces = list(faces) if len(faces) > 0 else []

        eyes = []
        if self.eye_cascade is not None:
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                detected_eyes = self.eye_cascade.detectMultiScale(
                    roi_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15)
                )
                eyes.extend((x + ex, y + ey, ew, eh) for (ex, ey, ew, eh) in detected_eyes)

        return faces, eyes

    def annotate(self, image: np.ndarray, faces: list, eyes: list) -> np.ndarray:
        """Draw detection boxes on image: faces thick and labelled, eyes thin."""
        annotated = image.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(annotated, "Face", (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(annotated, (ex, ey), (ex+ew, ey+eh), (255, 100, 0), 1)
        return annotated

    def benchmark_on_synthetic(self, n_images: int = 10) -> dict:
        """Time detection on synthetic images (face-like ovals on noise) on this machine."""
        times = []
        for _ in range(n_images):
            img = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)
            cv2.ellipse(img, (320, 240), (80, 100), 0, 0, 360, (200, 170, 150), -1)
            cv2.circle(img, (290, 220), 15, (80, 60, 40), -1)  # left eye
            cv2.circle(img, (350, 220), 15, (80, 60, 40), -1)  # right eye

            t0 = time.time()
            self.detect(img)
            times.append(time.time() - t0)

        avg_time = max(float(np.mean(times)), 1e-6)
        return {"avg_detection_time_ms": avg_time * 1000, "fps_estimate": 1 / avg_time, "n_images": n_images}


# =============================================================================
# 2. MOTION DETECTOR
# =============================================================================

class MotionDetector:
    """
    Background subtraction motion detection with a Gaussian mixture model (MOG2): it keeps a statistical model of
    the background and flags pixels that deviate from it as foreground (motion). No neural network.
    """

    def __init__(self, history: int = None, threshold: float = None, settings: dict = None):
        self.cfg = (settings or SETTINGS)["motion"]
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history or self.cfg["history"],
            varThreshold=threshold or self.cfg["var_threshold"],
            detectShadows=True
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.frame_count = 0
        self.motion_events: list[dict] = []

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, list, float]:
        """
        Process one frame for motion.
        Returns: (mask, contours, motion_area_ratio)
        """
        fg_mask = self.bg_subtractor.apply(frame)
        # Remove shadows (grey pixels become 0)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        # Morphological operations to reduce noise
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)
        fg_mask = cv2.dilate(fg_mask, self.kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        significant = [c for c in contours if cv2.contourArea(c) > self.cfg["min_area"]]

        motion_area = sum(cv2.contourArea(c) for c in significant)
        motion_ratio = motion_area / (frame.shape[0] * frame.shape[1])

        self.frame_count += 1
        if significant and motion_ratio > self.cfg["motion_ratio"]:
            self.motion_events.append({
                "frame": self.frame_count,
                "objects": len(significant),
                "area_ratio": motion_ratio
            })

        return fg_mask, significant, motion_ratio

    def annotate(self, frame: np.ndarray, contours: list, motion_ratio: float) -> np.ndarray:
        annotated = frame.copy()
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 0, 255), 2)

        color = (0, 0, 255) if motion_ratio > 0.05 else (0, 255, 0)
        status = "MOTION DETECTED" if motion_ratio > self.cfg["motion_ratio"] else "No Motion"
        cv2.putText(annotated, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(annotated, f"Motion: {motion_ratio:.1%}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return annotated

    def simulate_video(self, n_frames: int = 50) -> list[dict]:
        """Simulate a video: a still background, then a rectangle moving across from frame 11."""
        events = []
        bg = np.ones((480, 640, 3), dtype=np.uint8) * 180
        x_pos = 100

        for frame_idx in range(n_frames):
            frame = bg.copy()
            if frame_idx > 10:
                x_pos += 10
                cv2.rectangle(frame, (x_pos, 200), (x_pos + 60, 300), (50, 50, 200), -1)

            _, contours, ratio = self.process_frame(frame)
            events.append({"frame": frame_idx, "motion_ratio": ratio, "objects": len(contours)})

        return events


# =============================================================================
# 3. IMAGE ANALYSIS PIPELINE
# =============================================================================

class ImageAnalyzer:
    """Classical image analysis: histograms, edges, sharpness, contours."""

    def __init__(self, settings: dict = None):
        self.cfg = (settings or SETTINGS)["image"]

    def analyze(self, image: np.ndarray) -> dict:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        edges = cv2.Canny(gray, self.cfg["canny_low"], self.cfg["canny_high"])
        edge_density = edges.sum() / (255 * gray.size)

        # Blur level (Laplacian variance, higher = sharper)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        mean_brightness = float(np.average(np.arange(256), weights=hist))

        # Contour count (object-like regions)
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return {
            "shape": image.shape,
            "mean_brightness": round(mean_brightness, 1),
            "sharpness_score": round(float(laplacian_var), 2),
            "edge_density": round(float(edge_density), 4),
            "contour_count": len(contours),
            "is_blurry": bool(laplacian_var < self.cfg["blur_threshold"]),
        }

    def generate_synthetic_analysis_plot(self) -> str:
        """Generate a synthetic demo image and an analysis figure; returns the PNG path."""
        img = np.zeros((300, 400, 3), dtype=np.uint8)
        cv2.rectangle(img, (50, 50), (150, 150), (100, 200, 100), -1)
        cv2.circle(img, (300, 150), 80, (200, 100, 100), -1)
        cv2.line(img, (0, 200), (400, 200), (200, 200, 50), 3)
        img = cv2.GaussianBlur(img, (3, 3), 0)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, self.cfg["canny_low"], self.cfg["canny_high"])
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("Image Analysis Pipeline (classic-vision)", fontsize=13, fontweight="bold")

        axes[0, 0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title("Original Image (Synthetic)")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(edges, cmap="gray")
        axes[0, 1].set_title("Canny Edge Detection")
        axes[0, 1].axis("off")

        axes[1, 0].bar(range(256), hist, color="#3498db", alpha=0.7, width=1)
        axes[1, 0].set_title("Grayscale Histogram")
        axes[1, 0].set_xlabel("Pixel Intensity")
        axes[1, 0].set_ylabel("Frequency")

        analysis = self.analyze(img)
        metrics = [f"{k}: {v}" for k, v in analysis.items() if k != "shape"]
        axes[1, 1].text(0.05, 0.95, "\n".join(metrics), transform=axes[1, 1].transAxes,
                        verticalalignment="top", fontfamily="monospace", fontsize=10,
                        bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))
        axes[1, 1].set_title("Analysis Metrics")
        axes[1, 1].axis("off")

        plt.tight_layout()
        out_path = str(RESULTS_DIR / "cv_analysis.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        return out_path


# =============================================================================
# COMMAND LINE
# =============================================================================

def main():
    logger.info("Classic vision: faces, motion and image analysis (OpenCV, CPU only)")
    logger.info("=" * 60)

    logger.info("\nTask 1: Face detection (Haar cascade)")
    try:
        detector = HaarFaceDetector()
        bench = detector.benchmark_on_synthetic(n_images=20)
        logger.info(f"  Avg detection time on this machine: {bench['avg_detection_time_ms']:.1f}ms")
        logger.info(f"  Estimated FPS on this machine:      {bench['fps_estimate']:.1f}")
    except FileNotFoundError as e:
        logger.warning(f"Skipping face detection: {e}")

    logger.info("\nTask 2: Motion detection (MOG2 background subtraction)")
    motion_det = MotionDetector()
    events = motion_det.simulate_video(n_frames=60)
    motion_frames = [e for e in events if e["motion_ratio"] > motion_det.cfg["motion_ratio"]]
    logger.info(f"  Frames processed:   {len(events)}")
    logger.info(f"  Motion frames:      {len(motion_frames)}")
    logger.info(f"  Total events:       {len(motion_det.motion_events)}")

    logger.info("\nTask 3: Image analysis")
    analyzer = ImageAnalyzer()
    img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    logger.info(f"  Analysis of a noise image: {analyzer.analyze(img)}")
    plot_path = analyzer.generate_synthetic_analysis_plot()
    logger.info(f"  Analysis plot saved -> {plot_path}")

    logger.info("\nDone. Demo page: streamlit run app.py")


if __name__ == "__main__":
    main()
