"""
Draws the plots of the tagging slides (LaTeX/nlp_pos.tex, LaTeX/nlp_pos_nltk.tex, LaTeX/nlp_ner_spacy.tex).
Each plot uses the Penn Treebank sample of NLTK and the same code as the listings on the slides.

Run: conda run -n genai python figures.py
"""
import collections
import sys
from pathlib import Path

import nltk
from nltk.corpus import treebank

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_style import plt, save

WIDE = (3.2, 1.36)      # one CheatSheet column, at its height limit

sents = [[(w, t) for w, t in s if t != "-NONE-"] for s in treebank.tagged_sents()]
train, test = sents[:3500], sents[3500:]
PATTERNS = [(r"^-?[0-9]+(\.[0-9]+)?$", "CD"), (r"^(The|the|A|a|An|an)$", "DT"), (r".*ing$", "VBG"),
            (r".*ed$", "VBD"), (r".*ly$", "RB"), (r".*s$", "NNS"), (r"^[A-Z].*$", "NNP"), (r".*", "NN")]


def chain(data):
    rules = nltk.RegexpTagger(PATTERNS)
    one = nltk.UnigramTagger(data, backoff=rules)
    return rules, one, nltk.BigramTagger(data, backoff=one)


def tag_counts():
    top = collections.Counter(t for s in sents for _, t in s).most_common(10)
    names = [t if t not in (",", ".") else {",": "comma", ".": "stop"}[t] for t, _ in top]
    fig, ax = plt.subplots(figsize=WIDE)
    ax.bar(names, [n / 1000 for _, n in top], color="0.75", edgecolor="0.2", linewidth=0.6)
    ax.set_ylabel("thousands")
    ax.tick_params(axis="x", labelsize=6)
    save(fig, "tagging_tag_counts")


def compare():
    rules, one, two = chain(train)
    scores = [("default NN", nltk.DefaultTagger("NN")), ("spelling rules", rules),
              ("bigram alone", nltk.BigramTagger(train)), ("unigram alone", nltk.UnigramTagger(train)),
              ("unigram + rules", one), ("bigram + unigram + rules", two)]
    names = [n for n, _ in scores]
    values = [100 * t.accuracy(test) for _, t in scores]
    fig, ax = plt.subplots(figsize=WIDE)
    bars = ax.barh(names, values, color="0.75", edgecolor="0.2", linewidth=0.6)
    ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("accuracy on 414 unseen sentences (percent)")
    ax.tick_params(axis="y", labelsize=6)
    save(fig, "tagging_compare")


def learning():
    sizes = [50, 100, 200, 500, 1000, 2000, 3500]
    rules = [100 * chain(train[:n])[0].accuracy(test) for n in sizes]
    alone = [100 * nltk.UnigramTagger(train[:n]).accuracy(test) for n in sizes]
    full = [100 * chain(train[:n])[2].accuracy(test) for n in sizes]
    fig, ax = plt.subplots(figsize=WIDE)
    ax.semilogx(sizes, full, marker="o", label="full chain")
    ax.semilogx(sizes, alone, marker="s", label="unigram alone")
    ax.semilogx(sizes, rules, marker="^", label="rules only (no training)")
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.tick_params(axis="x", labelsize=6)
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("training sentences (log scale)")
    ax.set_ylabel("accuracy")
    ax.legend(loc="lower right", fontsize=6)
    save(fig, "tagging_learning")
    for n, a, b, c in zip(sizes, rules, alone, full):
        print(n, round(a, 1), round(b, 1), round(c, 1))


if __name__ == "__main__":
    tag_counts()
    compare()
    learning()
