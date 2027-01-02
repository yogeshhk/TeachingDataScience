"""
Draws the plots of the Data Munging slides (LaTeX/data_preparation_short.tex).

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_data import path
from slide_style import plt, save

LOW = 1.36              # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)     # a picture beside text (see LaTeX/topic_helpers.tex)


def fare_hist():
    fare = pd.read_csv(path("titanic.csv"))["Fare"]
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.hist(fare, bins=40, color="0.75", edgecolor="0.2", linewidth=0.5)
    ax.axvline(fare.median(), color="0.0", linestyle="-", label="median")
    ax.axvline(fare.mean(), color="0.0", linestyle="--", label="mean")
    ax.set(xlabel="fare", ylabel="passengers")
    ax.legend()
    save(fig, "munging_fare_hist")


def missing_bars():
    t = pd.read_csv(path("titanic.csv"))
    share = 100 * t[["Age", "Cabin"]].isna().groupby(t["Pclass"]).mean()
    where = np.arange(3)
    fig, ax = plt.subplots(figsize=BESIDE)
    for shift, name, hatch, face in [(-0.2, "Age", "", "0.35"), (0.2, "Cabin", "///", "white")]:
        bars = ax.bar(where + shift, share[name], 0.4, label=name, color=face, hatch=hatch, edgecolor="0.0",
                      linewidth=0.5)
        ax.bar_label(bars, fmt="%.0f", fontsize=6)
    ax.set(xticks=where, xticklabels=["1st", "2nd", "3rd"], xlabel="passenger class", ylabel="% missing",
           ylim=(0, 140), yticks=[0, 50, 100])
    ax.legend(ncol=2, loc="upper left")
    save(fig, "munging_missing")


def iqr_box():
    ozone = pd.read_csv(path("ozone.csv"))["Ozone"].dropna()
    q1, q3 = ozone.quantile([0.25, 0.75])
    high = q3 + 1.5 * (q3 - q1)
    fig, ax = plt.subplots(figsize=(2.7, 1.1))
    ax.boxplot(ozone, vert=False, widths=0.5, flierprops=dict(marker="x", markersize=5))
    ax.axvline(high, color="0.0", linestyle="--")
    ax.text(high - 2, 1.38, f"limit {high:.1f}", ha="right", fontsize=7)
    for value, name in [(q1, "Q1"), (q3, "Q3")]:
        ax.text(value, 0.6, name, ha="center", va="top", fontsize=7)
    ax.set(yticks=[], xlabel="ozone (ppb)", ylim=(0.35, 1.6), xlim=(-6, 188))
    ax.spines["left"].set_visible(False)
    save(fig, "munging_iqr")


def scaling():
    t = pd.read_csv(path("titanic.csv"))[["Age", "Fare"]].dropna()
    z = (t - t.mean()) / t.std()
    fig, axes = plt.subplots(1, 2, figsize=(2.8, 1.2))
    for ax, data, title, x, y in zip(axes, [t, z], ["raw: one shared unit", "standardised"],
                                     ["age (years)", "age (z)"], ["fare", "fare (z)"]):
        ax.plot(data["Age"], data["Fare"], "o", color="0.0", markersize=1.2, linestyle="none")
        ax.set(title=title, xlabel=x, ylabel=y)
    axes[0].set(xlim=(-10, 520), ylim=(-10, 520), xticks=[0, 500], yticks=[0, 500])
    save(fig, "munging_scaling")


def correlation():
    o = pd.read_csv(path("ozone.csv")).dropna(subset=["Ozone"])
    x = np.linspace(-3, 3, 41)
    panels = [(o["Temp"], o["Ozone"], "temperature", "ozone"), (o["Wind"], o["Ozone"], "wind", "ozone"),
              (x, x**2, "x", "x squared")]
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.25))
    for ax, (a, b, xname, yname) in zip(axes, panels):
        r = np.corrcoef(a, b)[0, 1]
        ax.plot(a, b, "o", color="0.0", markersize=1.4, linestyle="none")
        ax.set(title=f"r = {r:.2f}".replace("-0.00", "0.00"), xlabel=xname, ylabel=yname, xticks=[], yticks=[])
        ax.xaxis.labelpad = ax.yaxis.labelpad = 2
    save(fig, "munging_correlation")


if __name__ == "__main__":
    for draw in (fare_hist, missing_bars, iqr_box, scaling, correlation):
        draw()
    print("done")
