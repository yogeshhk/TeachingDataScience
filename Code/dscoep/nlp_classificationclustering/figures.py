"""
Draws the plots of the Classification and Clustering slides (LaTeX/nlp_classification.tex, nlp_classification_nltk.tex,
nlp_clustering.tex). Each plot uses the same data and settings as the listing beside it. The NLTK corpus brown must be
installed; nothing is downloaded.

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.corpus import brown
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_data
from slide_style import plt, save

LOW = 1.36              # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)     # a picture beside text (see LaTeX/topic_helpers.tex)
plt.rcParams["hatch.linewidth"] = 0.5


def spam_words():
    d = pd.read_csv(slide_data.path("sms.tsv"), sep="\t", names=["label", "text"], quoting=3)
    tr, _, ytr, _ = train_test_split(d.text, d.label, test_size=0.25, random_state=0, stratify=d.label)
    model = make_pipeline(CountVectorizer(), MultinomialNB()).fit(tr, ytr)
    words = ["claim", "free", "call", "the", "you", "ok"]
    p = np.exp(model[1].feature_log_prob_[:, [model[0].vocabulary_[w] for w in words]])
    fig, ax = plt.subplots(figsize=BESIDE)
    x = np.arange(len(words))
    for i, (name, face, hatch) in enumerate([("in ham", "white", ""), ("in spam", "0.75", "////")]):
        ax.bar(x + 0.4 * i - 0.2, 100 * p[i], 0.4, facecolor=face, edgecolor="0.1", hatch=hatch, label=name,
               linewidth=0.6)
    ax.set_xticks(x, words)
    ax.set_ylabel("% of all words")
    ax.legend()
    save(fig, "textclass_spam_words")


def reviews():
    r = pd.read_csv(slide_data.path("Restaurant_Reviews.tsv"), sep="\t", quoting=3)
    tr, te, ytr, yte = train_test_split(r.Review, r.Liked, test_size=0.25, random_state=0, stratify=r.Liked)
    return make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(tr, ytr), te, yte


def review_weights():
    model, _, _ = reviews()
    words = model[0].get_feature_names_out()
    coef = model[1].coef_[0]
    order = np.argsort(coef)
    pick = np.r_[order[:5], order[-5:]]
    fig, ax = plt.subplots(figsize=(2.2, 1.55))
    y = np.arange(len(pick))
    bars = ax.barh(y, coef[pick], edgecolor="0.1", linewidth=0.6)
    for bar, value in zip(bars, coef[pick]):
        bar.set(facecolor="0.75" if value > 0 else "white", hatch="////" if value > 0 else "")
    ax.set_yticks(y, words[pick], fontsize=6.5)
    ax.axvline(0, color="0.0", linewidth=0.7)
    ax.set_xlabel("weight (negative: not liked)")
    save(fig, "textclass_review_weights")


def sigmoid():
    z = np.linspace(-6, 6, 200)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(z, 1 / (1 + np.exp(-z)))
    ax.axhline(0.5, color="0.5", linewidth=0.7, linestyle=":")
    ax.axvline(0, color="0.5", linewidth=0.7, linestyle=":")
    ax.text(-5.8, 0.57, "say: not liked")
    ax.text(0.5, 0.32, "say: liked")
    ax.set(xlabel="score z = sum of word weights", ylabel="P(liked)", yticks=[0, 0.5, 1])
    save(fig, "textclass_sigmoid")


def confusion():
    model, te, yte = reviews()
    m = confusion_matrix(yte, model.predict(te))
    fig, ax = plt.subplots(figsize=(1.9, LOW))
    names = ["not liked", "liked"]
    for (r, c), value in np.ndenumerate(m):
        right = r == c
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor="white", edgecolor="0.2",
                                   hatch=None if right else "///", linewidth=0.7))
        ax.text(c + 0.5, r + 0.5, value, ha="center", va="center", fontsize=9, fontweight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(xlim=(0, 2), ylim=(2, 0), xlabel="predicted", ylabel="true")
    ax.set_xticks([0.5, 1.5], names)
    ax.set_yticks([0.5, 1.5], names, rotation=90, va="center")
    ax.tick_params(length=0)
    save(fig, "textclass_confusion")


POINTS = np.array([[1, 1], [1.5, 2], [2, 1.2], [6, 5], [7, 6], [6.5, 4.2]])


def kmeans_steps():
    centres = POINTS[[0, 1]].astype(float)
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.2), sharex=True, sharey=True)
    for step, ax in enumerate(axes):
        label = np.linalg.norm(POINTS[:, None] - centres[None], axis=2).argmin(axis=1)
        for k, marker, face in [(0, "o", "white"), (1, "s", "0.6")]:
            ax.scatter(*POINTS[label == k].T, marker=marker, s=18, facecolor=face, edgecolor="0.0", linewidth=0.8)
        ax.scatter(*centres.T, marker="x", s=45, color="0.0", linewidth=1.5)
        for k in (0, 1):
            ax.annotate(f"c{k}", centres[k], xytext=(2, -8), textcoords="offset points", fontsize=6.5)
        ax.set_title(["start", "after 1 update", "after 2 updates"][step], pad=2)
        ax.set(xticks=[], yticks=[], xlim=(0, 8.3), ylim=(0, 7))
        centres = np.array([POINTS[label == k].mean(axis=0) for k in (0, 1)])
    save(fig, "textclass_kmeans_steps")


def brown_docs():
    ids = brown.fileids(categories=["government", "religion", "romance"])
    docs = [" ".join(brown.words(i)) for i in ids]
    labels = [brown.categories(i)[0] for i in ids]
    return docs, labels, TfidfVectorizer(stop_words="english", min_df=2).fit_transform(docs)


def tree():
    docs, labels, X = brown_docs()
    labels = np.array(labels)
    pick = np.r_[tuple(np.where(labels == c)[0][:4] for c in ["government", "religion", "romance"])]
    Z = linkage(X[pick].toarray(), method="average", metric="cosine")
    names = [f"{labels[i][:3]}{n % 4 + 1}" for n, i in enumerate(pick)]
    fig, ax = plt.subplots(figsize=(3.3, LOW))
    dendrogram(Z, labels=names, ax=ax, color_threshold=0, above_threshold_color="0.0", leaf_font_size=6.5,
               leaf_rotation=90)
    low, high = Z[:, 2].min(), Z[:, 2].max()
    ax.set_ylim(low - 0.05, high + 0.02)
    ax.set_ylabel("cosine distance")
    save(fig, "textclass_tree")


def choose_k():
    docs, labels, X = brown_docs()
    ks = [2, 3, 4, 5, 6]
    models = [KMeans(k, n_init=10, random_state=0).fit(X) for k in ks]
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.2))
    axes[0].plot(ks, [m.inertia_ for m in models], marker="o")
    axes[0].set_title("inertia", pad=2)
    axes[1].plot(ks, [silhouette_score(X, m.labels_, metric="cosine") for m in models], marker="s")
    axes[1].set_title("silhouette", pad=2)
    axes[1].set_ylim(0, 0.08)
    for ax in axes:
        ax.set_xlabel("K")
        ax.set_xticks(ks)
    save(fig, "textclass_choose_k")


if __name__ == "__main__":
    spam_words()
    sigmoid()
    review_weights()
    confusion()
    kmeans_steps()
    tree()
    choose_k()
