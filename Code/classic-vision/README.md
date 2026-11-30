# Project: classic-vision

> Status: built: yes | measured: one run on a laptop (synthetic images), old laptop and Pi pending | reviewed-by-author: no

Classical computer vision with OpenCV on a CPU-only machine: face detection, motion detection and image analysis,
with no deep learning and no GPU. The tasks a camera on a Raspberry Pi or an old laptop most often needs, done by
methods that predate neural networks. Moved here from the FrugalAI repo (originally the AIOOLL repo).

## Problem and scope

| Task | Method | Input |
|------|--------|-------|
| Face detection | Haar cascade (frontal face, then eyes inside each face) | An image or a camera frame |
| Motion detection | MOG2 background subtraction, then contours | A sequence of frames |
| Image analysis | Canny edges, Laplacian sharpness, histogram, contours | Any image |

No language model, no network. The cascade files ship with OpenCV (`cv2.data.haarcascades`); a copy in `models/`
wins if you add one. The tests and the demo use synthetic images, so nothing is downloaded.

## Shape
- `classicvision.py`: the core classes, `HaarFaceDetector`, `MotionDetector` and `ImageAnalyzer`. No UI code.
- `config.yaml`: the choices (detector scale and neighbours, minimum sizes, motion and blur thresholds).
- `app.py`: the Streamlit page; it only draws and calls the core.
- `environment.yml`: conda environment `classic-vision` for a fresh machine; the `genai` environment also runs it.

## What is in here

| Path | What |
|------|------|
| `classicvision.py` | The three tasks; `python classicvision.py` runs all three on synthetic input |
| `config.yaml` | Detector settings and thresholds |
| `app.py` | Streamlit page: upload a photo or use a synthetic one |
| `results/` | Written by a run: the analysis figure |
| `tests/test_cv.py` | Offline tests on synthetic images |

## Run it
From `Code/classic-vision/`, in the `genai` conda environment:

```bash
conda run -n genai python classicvision.py          # all three tasks, timing printed for this machine
conda run -n genai streamlit run app.py             # the demo page
```

## Evaluation
The tests check the analysis keys and ranges, that a blank image is reported blurry and a sharp one is not, that
motion is found once the synthetic object starts moving, and that the face detector loads its bundled cascade. There
is no labelled photo set yet, so face detection accuracy is not measured.

## Measured resource use
One run, 2026-11-29, on a laptop with a 12th Gen Intel Core i7-1255U (12 logical cores, 16 GB RAM), CPU only,
`python classicvision.py`:
- Face detection (Haar cascade) on 20 synthetic images: 55.9 ms per image, about 17.9 frames per second.
- Motion detection: 60 synthetic frames processed.
- Whole script: 2.3 s wall time, 323 MB peak working set of the Python process.

Synthetic images only, one run, not a median; a real camera frame may take longer. The old laptop and the Raspberry
Pi 3 are still pending.

## Limits
- Haar cascades find frontal, well-lit faces; they miss turned faces and give false hits on textured areas.
- MOG2 needs a still camera; a moving camera or changing light reads as motion.

## Tests
From `Code/classic-vision/`: `conda run -n genai python -m pytest tests -q`. Offline, synthetic images only.
