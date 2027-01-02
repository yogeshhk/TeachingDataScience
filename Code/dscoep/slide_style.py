"""
One look for every figure of the DSCoEP Python and NLP lectures.

A figure script in Code/dscoep/<lecture>/:
  import sys, pathlib
  sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
  from slide_style import plt, save, HATCHES

  fig, ax = plt.subplots()
  ax.plot(x, y, label="measured")
  save(fig, "numpy_fft_peak")          # writes LaTeX/images/numpy_fft_peak.pdf

Black, greys, line styles, markers and hatches only: every figure must read on a black-and-white printer. The default
size is one CheatSheet column, so text prints at the size set here. The CheatSheet also limits the height of a picture
(LaTeX/dscoep_cheatsheet_settings.tex): a figure taller than that is shrunk, and its text with it.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

IMAGE_DIR = Path(__file__).resolve().parents[2] / "LaTeX" / "images"
COLUMN = (3.2, 1.9)                      # inches: one CheatSheet column
GREYS = ["0.0", "0.45", "0.7", "0.25"]
HATCHES = ["", "///", "...", "xxx"]      # for bars and filled areas
MARKERS = ["o", "s", "^", "x"]

plt.rcParams.update({
    "figure.figsize": COLUMN, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4,
    "axes.prop_cycle": cycler(color=GREYS) + cycler(linestyle=["-", "--", ":", "-."]),
    "image.cmap": "Greys", "pdf.fonttype": 42, "savefig.dpi": 200,
})


def save(fig, name, folder=IMAGE_DIR):
    """Save as a vector PDF. The name starts with the lecture topic, for example numpy_ or evaluation_."""
    target = Path(folder) / f"{name}.pdf"
    fig.tight_layout(pad=0.3)
    fig.savefig(target, metadata={"CreationDate": None})      # same picture, same file
    plt.close(fig)
    return target
