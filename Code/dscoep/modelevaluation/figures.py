"""
Draws the plots of the Model Evaluation slides (LaTeX/ml_evaluation_sklearn.tex).
Each plot uses the same data and the same code as the listing beside it on the slide.

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.datasets import make_classification
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import KFold, learning_curve, train_test_split, validation_curve
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_data
from slide_style import plt, save

LOW = 1.36              # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)     # a picture beside text (see LaTeX/topic_helpers.tex)
WIDE = (3.3, LOW)
plt.rcParams["hatch.linewidth"] = 0.5
plt.rcParams["hatch.color"] = "0.4"


def pima():
    data = pd.read_csv(slide_data.path("diabetes.csv"))
    return data.iloc[:, :8], data["Outcome"]


def pima_test():
    """The split and the model of the listings: true labels and predicted probabilities of the test rows."""
    X, y = pima()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=7)
    model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    return y_test.to_numpy(), model.predict_proba(X_test)[:, 1]


def folds():
    fig, ax = plt.subplots(figsize=(3.3, 1.25))
    for row in range(5):
        for block in range(5):
            test = row == block
            ax.add_patch(Rectangle((block, row), 0.96, 0.8, facecolor="white" if test else "0.85",
                                   edgecolor="0.2", hatch="////" if test else None, linewidth=0.6))
            if test:
                ax.text(block + 0.48, row + 0.4, "test", ha="center", va="center", fontsize=7, fontweight="bold",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
            else:
                ax.text(block + 0.48, row + 0.4, "train", ha="center", va="center", fontsize=7)
        ax.text(-0.1, row + 0.4, f"round {row + 1}", ha="right", va="center", fontsize=7)
        ax.text(5.08, row + 0.4, f"score {row + 1}", ha="left", va="center", fontsize=7)
    ax.set(xlim=(-1.15, 6.05), ylim=(4.85, -0.05))
    ax.axis("off")
    save(fig, "evaluation_folds")


def thresholds():
    y, p = pima_test()
    bins = np.linspace(0, 1, 16)
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.35), sharey=True)
    for ax, t in zip(axes, [0.2, 0.5, 0.8]):
        ax.hist(p[y == 0], bins, histtype="stepfilled", color="0.8", label="healthy")
        ax.hist(p[y == 1], bins, histtype="step", color="0.0", hatch="////", linewidth=0.8, label="diabetic")
        ax.axvline(t, color="0.0", linestyle="--", linewidth=1.2)
        ax.set_title(f"threshold {t}", pad=2, fontsize=7)
        ax.set(xticks=[0, 0.5, 1], xticklabels=["0", "0.5", "1"], xlim=(0, 1))
    axes[0].set_ylabel("patients")
    axes[1].set_xlabel("predicted probability")
    axes[0].legend(loc="upper right", fontsize=7, borderaxespad=0, handlelength=1)
    save(fig, "evaluation_thresholds")


def roc():
    y, p = pima_test()
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(fpr, tpr, linestyle="-", color="0.0", label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.45", label="coin toss")
    for t, marker in zip([0.2, 0.5, 0.8], "o s ^".split()):
        z = p >= t
        x, h = z[y == 0].mean(), z[y == 1].mean()
        ax.plot(x, h, marker, color="0.0", markerfacecolor="white", markersize=5, linestyle="none")
        ax.text(x + 0.04, h - 0.09, f"{t}", fontsize=7)
    ax.set(xlabel="false positive rate", ylabel="recall (TPR)", xlim=(-0.02, 1), ylim=(0, 1.02),
           xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.legend(loc="lower right", borderaxespad=0)
    save(fig, "evaluation_roc")


def precision_recall():
    y, p = pima_test()
    precision, recall, _ = precision_recall_curve(y, p)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(recall, precision, linestyle="-", color="0.0", label="model")
    ax.axhline(y.mean(), linestyle="--", color="0.45", label="random flags")
    for t, marker in zip([0.2, 0.5, 0.8], "o s ^".split()):
        z = p >= t
        x, h = z[y == 1].mean(), y[z].mean()
        ax.plot(x, h, marker, color="0.0", markerfacecolor="white", markersize=5, linestyle="none")
        ax.text(x, h + 0.07, f"{t}", fontsize=7, ha="center")
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1.02), ylim=(-0.16, 1.08), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.legend(loc="lower left", borderaxespad=0.2)
    save(fig, "evaluation_pr")


def imbalance():
    X, y = make_classification(n_samples=20000, weights=[0.99], flip_y=0, class_sep=1.0, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
    p = LogisticRegression(max_iter=1000).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, p)
    precision, recall, _ = precision_recall_curve(y_test, p)
    fig, (a, b) = plt.subplots(1, 2, figsize=WIDE)
    a.plot(fpr, tpr, linestyle="-", color="0.0")
    a.plot([0, 1], [0, 1], linestyle="--", color="0.45")
    a.set(xlabel="false positive rate", ylabel="recall", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    a.set_title("ROC: area 0.90", pad=2, fontsize=7)
    b.plot(recall, precision, linestyle="-", color="0.0")
    b.axhline(0.01, linestyle="--", color="0.45")
    b.set(xlabel="recall", ylabel="precision", xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], ylim=(-0.03, 1.05))
    b.set_title("precision-recall: area 0.47", pad=2, fontsize=7)
    save(fig, "evaluation_imbalance")


def residuals():
    data = pd.read_csv(slide_data.path("Advertising.csv"), index_col=0)
    X, y = data[["TV", "Radio", "Newspaper"]], data["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=7)
    pred = LinearRegression().fit(X_train, y_train).predict(X_test)
    left = y_test - pred
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax.plot(pred, left, "o", color="0.0", markersize=2.8, linestyle="none")
    a, b, c = np.polyfit(pred, left, 2)
    x = np.linspace(pred.min(), pred.max(), 100)
    ax.plot(x, a * x**2 + b * x + c, color="0.45", linestyle="-")
    ax.set(xlabel="predicted sales", yticks=[-4, -2, 0, 2])
    ax.set_ylabel("residual", labelpad=1)
    save(fig, "evaluation_residuals")


def fits():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 1, 30))
    t = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, 30)
    fine = np.linspace(x.min(), x.max(), 600)
    fig, axes = plt.subplots(1, 3, figsize=(3.3, 1.25), sharey=True)
    for ax, degree, name in zip(axes, [1, 3, 15], ["underfit", "good fit", "overfit"]):
        curve = np.polynomial.Polynomial.fit(x, t, degree)
        ax.plot(x, t, "o", color="0.5", markersize=2.2, linestyle="none")
        ax.plot(fine, curve(fine), color="0.0", linestyle="-", linewidth=1.1)
        ax.set(xticks=[], yticks=[], ylim=(-2, 2))
        ax.set_title(f"degree {degree}: {name}", pad=2, fontsize=7)
    save(fig, "evaluation_fits")


def validation():
    X, y = pima()
    folds10 = KFold(n_splits=10, shuffle=True, random_state=7)
    depth = list(range(1, 13))
    train, val = validation_curve(DecisionTreeClassifier(random_state=0), X, y, param_name="max_depth",
                                  param_range=depth, cv=folds10)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(depth, train.mean(axis=1), "o-", color="0.0", markersize=3, label="training")
    ax.plot(depth, val.mean(axis=1), "s--", color="0.45", markersize=3, label="validation")
    ax.set(xlabel="tree depth", ylabel="accuracy", xticks=[1, 4, 8, 12], ylim=(0.65, 1.01))
    ax.legend(loc="upper left", borderaxespad=0)
    save(fig, "evaluation_validation_curve")


def learning():
    X, y = pima()
    folds10 = KFold(n_splits=10, shuffle=True, random_state=7)
    n, train, val = learning_curve(LogisticRegression(max_iter=1000), X, y, cv=folds10,
                                   train_sizes=[50, 100, 200, 400, 690], shuffle=True, random_state=0)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(n, train.mean(axis=1), "o-", color="0.0", markersize=3, label="training")
    ax.plot(n, val.mean(axis=1), "s--", color="0.45", markersize=3, label="validation")
    ax.set(xlabel="training rows", ylabel="accuracy", ylim=(0.65, 0.9), xticks=[50, 200, 400, 690])
    ax.legend(loc="upper right", borderaxespad=0)
    save(fig, "evaluation_learning_curve")


if __name__ == "__main__":
    for draw in (folds, thresholds, roc, precision_recall, imbalance, residuals, fits, validation, learning):
        draw()
