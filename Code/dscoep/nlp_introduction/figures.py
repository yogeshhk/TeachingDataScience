"""
Figures of the DSCoEP NLP Introduction lecture (LaTeX/nlp_intro.tex). Needs the installed NLTK movie_reviews corpus
and the spaCy model en_core_web_sm; downloads nothing.

Run: conda run -n genai python Code/dscoep/nlp_introduction/figures.py
"""
import collections
import pathlib
import sys

import spacy                                    # loaded first: on Windows it can fail after other libraries
from matplotlib.patches import FancyArrowPatch
from nltk.corpus import movie_reviews

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from slide_style import plt, save


def dependency(nlp):
    """The dependency arcs spaCy finds for the sentence of the slide."""
    doc = nlp("The robot lifted two red boxes.")
    tokens = [t for t in doc if not t.is_punct]
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    for t in tokens:
        ax.text(t.i, 0, t.text, ha="center", va="top", fontsize=9)
        ax.text(t.i, -0.42, t.pos_, ha="center", va="top", fontsize=7, color="0.35")
        if t.head.i == t.i:
            ax.annotate("root", (t.i, 0.05), (t.i, 1.75), ha="center", fontsize=7,
                        arrowprops={"arrowstyle": "->", "color": "black", "lw": 0.8})
            continue
        start, end = t.head.i, t.i
        height = 0.5 * abs(end - start)
        bend = -height if end > start else height
        ax.add_patch(FancyArrowPatch((start, 0.05), (end, 0.05), arrowstyle="->", mutation_scale=7, lw=0.8,
                                     connectionstyle=f"arc3,rad={bend / abs(end - start):.2f}", color="black"))
        ax.text((start + end) / 2, 0.05 + height / 2 + 0.03, t.dep_, ha="center", va="bottom", fontsize=7,
                bbox={"fc": "white", "ec": "none", "pad": 0.3})
    ax.set_xlim(-0.6, len(tokens) - 0.4)
    ax.set_ylim(-0.75, 2.0)
    ax.axis("off")
    save(fig, "nlpintro_dependency")


def zipf():
    """Word counts against rank: a few words are very common, very many are rare."""
    counts = collections.Counter(w.lower() for w in movie_reviews.words() if w.isalpha())
    values = sorted(counts.values(), reverse=True)
    once = sum(1 for v in values if v == 1)
    fig, ax = plt.subplots(figsize=(3.2, 1.9))
    ax.loglog(range(1, len(values) + 1), values)
    for rank, word in [(1, counts.most_common(1)[0][0]), (100, counts.most_common(100)[-1][0])]:
        ax.plot([rank], [values[rank - 1]], "ko", ms=3)
        ax.annotate(f'"{word}", rank {rank}', (rank, values[rank - 1]), (rank * 2.2, values[rank - 1] * 1.3),
                    fontsize=7)
    ax.annotate(f"{once:,} words\nappear once", (len(values) * 0.8, 1), (700, 2500), fontsize=7,
                arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.set_xlabel("rank of the word (log scale)")
    ax.set_ylabel("count (log scale)")
    save(fig, "nlpintro_zipf")


if __name__ == "__main__":
    dependency(spacy.load("en_core_web_sm"))
    zipf()
    print("done")
