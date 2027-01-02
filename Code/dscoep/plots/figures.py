"""
Draws the pictures of the Plots slides (LaTeX/python_plotting.tex, LaTeX/python_intro_bokeh.tex), names plots_*.

A listing with a "%figure: name width height" line above it is run as typed on the slide, and the figure it makes is
saved, so picture and code cannot differ. The other pictures are drawn below. Those of the Plotly slides are STILL
pictures in Matplotlib from the same data: saving a Plotly figure as a picture needs the package kaleido.

Run: conda run -n genai python figures.py
"""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_style import plt, save as save_styled, MARKERS
import slide_data

LATEX = Path(__file__).resolve().parents[3] / "LaTeX"
LOW = 1.36                  # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)         # a picture beside text (see LaTeX/topic_helpers.tex)
WIDE = (3.3, LOW)           # one CheatSheet column
FIGURE = re.compile(
    r"^%figure: (\S+) (\S+) (\S+)\n((?:%setup:[^\n]*\n)*)\\begin\{lstlisting\}[^\n]*\n(.*?)^\\end\{lstlisting\}",
    re.DOTALL | re.MULTILINE)


def save(fig, name):
    """Solid outlines (the dashed line cycle would break up markers and bars), then lay out twice: once is not always
    enough to keep the y label inside a small figure."""
    for ax in fig.axes:
        for shape in [*ax.collections, *ax.patches]:
            shape.set_linestyle("solid")
    fig.tight_layout(pad=0.3)
    save_styled(fig, name)


def source_of(listing):
    """The typed lines of a >>> listing."""
    return "\n".join(line[4:] for line in listing.splitlines() if line.startswith((">>> ", "... ")))


def from_slides():
    work = tempfile.mkdtemp()
    for name in slide_data.FILES:
        shutil.copy(slide_data.path(name), work)
    old = os.getcwd()
    os.chdir(work)
    try:
        for tex in ("python_plotting.tex",):
            text = (LATEX / tex).read_text(encoding="utf-8")
            for name, width, height, setup, listing in FIGURE.findall(text):
                space = {}
                with plt.rc_context({"figure.figsize": (float(width), float(height))}):
                    exec("\n".join(line[len("%setup: "):] for line in setup.splitlines()), space)
                    exec(source_of(listing), space)
                    fig = plt.gcf()
                    for ax in fig.axes:
                        ax.tick_params(labelsize=7)
                    if name == "plots_heatmap":         # sixteen numbers in a small picture
                        # Seaborn older than 0.13 with a recent Matplotlib numbers only the first row: number all
                        for text_in_cell in list(fig.axes[0].texts):
                            text_in_cell.remove()
                        for (r, c), value in np.ndenumerate(space["c"].to_numpy()):
                            fig.axes[0].text(c + 0.5, r + 0.5, f"{value:.2g}", ha="center", va="center", fontsize=6.5,
                                             color="white" if value > 0.5 else "black")
                        fig.axes[0].set_xticklabels(["TV", "Radio", "News", "Sales"], rotation=0, fontsize=6.5)
                        fig.axes[0].set_yticklabels(["TV", "Radio", "News", "Sales"], rotation=0, fontsize=6.5)
                    save(fig, name)
                plt.close("all")
    finally:
        os.chdir(old)


def anscombe():
    x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    x4 = [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]
    ys = [[8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
          [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
          [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
          [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]]
    fig, axes = plt.subplots(1, 4, figsize=(3.3, 1.2), sharey=True)
    for ax, name, xs, y in zip(axes, "ABCD", [x, x, x, x4], ys):
        print("anscombe", name, np.mean(y).round(2), np.corrcoef(xs, y)[0, 1].round(2))
        ax.plot(xs, y, "o", color="0.0", markersize=2.5, linestyle="none")
        ax.set(title=name, xticks=[5, 15], xlim=(2, 21), ylim=(2, 14), yticks=[4, 8, 12])
    save(fig, "plots_anscombe")


def pie_bar():
    names, shares = list("ABCDE"), [22, 21, 20, 19, 18]
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE)
    a.pie(shares[::-1], labels=names[::-1], colors=["0.75"] * 5, wedgeprops=dict(edgecolor="0.0", linewidth=0.6),
          textprops=dict(fontsize=7), startangle=90)
    b.bar(names, shares, color="0.55")
    b.set(ylabel="percent", ylim=(0, 25))
    save(fig, "plots_pie_bar")


def ages():
    return pd.read_csv(slide_data.path("titanic.csv"))["Age"].dropna()


def three_views():
    age = ages()
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(3, 1, figsize=(3.3, LOW + 0.02), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1.5, 0.8]))
    axes[0].plot(age, rng.uniform(0, 1, len(age)), "o", color="0.0", markersize=1, linestyle="none", alpha=0.4)
    axes[1].hist(age, bins=24, color="0.6", edgecolor="white")
    axes[2].boxplot(age, orientation="horizontal", widths=0.6, flierprops=dict(markersize=2.5))
    for ax, name in zip(axes, ["dots", "count", "box"]):
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7)
    axes[2].set_xlabel("age (years)")
    save(fig, "plots_three_views")


def bins():
    age = ages()
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    for ax, n in zip(axes, [5, 50]):
        ax.hist(age, bins=n, color="0.55", edgecolor="white", linewidth=0.3)
        ax.set(title=f"{n} bins", xlabel="age (years)")
    save(fig, "plots_bins")


def cut_axis():
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE)
    for ax, low, title in [(a, 48, "axis from 48"), (b, 0, "axis from 0")]:
        ax.bar(["P", "Q"], [50, 52], color="0.55", edgecolor="0.0")
        ax.set(title=title, ylim=(low, 53 if low else 60))
    save(fig, "plots_cut_axis")


def twin_axis():
    t = np.arange(12)
    first = 20 + 1.5 * t                      # synthetic
    second = 100 + 2 * t                      # synthetic
    fig, axes = plt.subplots(1, 2, figsize=(3.4, LOW))
    for ax, limits in zip(axes, [(95, 125), (0, 140)]):
        a = ax.plot(t, first, "-", color="0.0", label="left: A")
        other = ax.twinx()
        b = other.plot(t, second, "--", color="0.45", label="right: B")
        ax.set(ylim=(15, 40), xlabel="month", title=f"right axis from {limits[0]}")
        other.set_ylim(limits)
        other.spines["right"].set_visible(True)
        ax.legend(a + b, ["A (left)", "B (right)"], loc="lower right", fontsize=6, borderaxespad=0.1)
    save(fig, "plots_twin_axis")


def missing():
    air = pd.read_csv(slide_data.path("ozone.csv"))
    fig, ax = plt.subplots(figsize=BESIDE)
    for month, style in [(5, "-"), (8, "--")]:
        ax.plot(air.loc[air["Month"] == month, "Temp"].to_numpy(), style, color="0.0")
    ax.set_ylim(50, 100)
    save(fig, "plots_missing")


def hover():
    tips = px.data.tips()
    top = tips.loc[tips["tip"].idxmax()]
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(tips["total_bill"], tips["tip"], "o", color="0.55", markersize=2, linestyle="none")
    ax.plot(top["total_bill"], top["tip"], "o", color="0.0", markersize=5)
    text = (f"total_bill={top['total_bill']}\ntip={top['tip']}\nday={top['day']}\nsize={top['size']}")
    ax.annotate(text, (top["total_bill"], top["tip"]), (5, 6), fontsize=6, va="center",
                bbox=dict(boxstyle="round", facecolor="white"), arrowprops=dict(arrowstyle="->", linewidth=0.7))
    ax.set(xlabel="total_bill", ylabel="tip", ylim=(0, 11))
    save(fig, "plots_hover")


def gapminder():
    df = px.data.gapminder().query("year == 2007")
    fig, ax = plt.subplots(figsize=BESIDE)
    for mark, (name, g) in zip(["o", "s", "^", "x", "D"], df.groupby("continent", sort=False)):
        ax.scatter(g["gdpPercap"], g["lifeExp"], s=g["pop"] ** 0.5 / 1200 + 3, marker=mark, facecolors="none"
                   if mark != "x" else "0.0", edgecolors="0.0" if mark != "x" else None, linewidths=0.6, label=name)
    ax.set(xscale="log", xlabel="gdpPercap (log)", ylabel="lifeExp", ylim=(10, 90))
    ax.legend(fontsize=6, loc="lower right", ncol=2, columnspacing=0.4, handletextpad=0.1, borderaxespad=0, labelspacing=0.2, markerscale=0.6)
    save(fig, "plots_gapminder")


def matrix():
    iris = px.data.iris()
    cols = ["sepal_length", "petal_length", "petal_width"]
    short = ["sep. len.", "pet. len.", "pet. wid."]
    fig, axes = plt.subplots(3, 3, figsize=(2.2, LOW + 0.25))
    for i, j in np.ndindex(3, 3):
        ax = axes[i, j]
        for mark, (_, g) in zip(MARKERS, iris.groupby("species")):
            picked = (g["petal_length"] < 2.5).all()
            ax.plot(g[cols[j]], g[cols[i]], mark, color="0.0" if picked else "0.65", markersize=1.4, linestyle="none",
                    markeredgewidth=0.5)
        ax.set(xticks=[], yticks=[])
        if i == 2:
            ax.set_xlabel(short[j], fontsize=6)
        if j == 0:
            ax.set_ylabel(short[i], fontsize=6)
    save(fig, "plots_matrix")


def slider():
    df = px.data.gapminder()
    years = [df["year"].min(), df["year"].max()]
    fig, axes = plt.subplots(1, 2, figsize=BESIDE, sharey=True)
    for ax, year in zip(axes, years):
        g = df[df["year"] == year]
        ax.plot(g["gdpPercap"], g["lifeExp"], "o", color="0.0", markersize=1.5, linestyle="none")
        ax.set(xscale="log", xlim=(200, 120000), ylim=(20, 90), title=str(year), xticks=[1000, 100000],
               xlabel="gdpPercap")
    axes[0].set_ylabel("lifeExp")
    save(fig, "plots_slider")


if __name__ == "__main__":
    for draw in (from_slides, anscombe, pie_bar, three_views, bins, cut_axis, twin_axis, missing, hover, gapminder,
                 matrix, slider):
        draw()
