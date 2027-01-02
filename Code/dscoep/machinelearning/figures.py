"""
Draws the plots of the machine learning slides (LaTeX/ml_intro_sklearn.tex, LaTeX/ml_sklearn_workflow.tex).
Each plot uses the same data and the same settings as the listing beside it on the slide.

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris, make_moons
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "python"))
import slide_data
from ml_sklearn_workflow import CATEGORY, NUMERIC, make_grasps
from slide_style import plt, save

LOW = 1.36              # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)     # a picture beside text (see LaTeX/topic_helpers.tex)
WIDE = (3.3, LOW)       # one CheatSheet column
SHADES = ListedColormap(["1.0", "0.88", "0.72"])
POINTS = [dict(marker="o", facecolor="white"), dict(marker="^", facecolor="0.45"), dict(marker="s", facecolor="0.0")]


def scatter_classes(ax, X, y, names=None, size=7):
    for label, style in enumerate(POINTS):
        pick = y == label
        ax.scatter(X[pick, 0], X[pick, 1], s=size, edgecolor="0.0", linewidth=0.5,
                   label=None if names is None else names[label], **style)


def label_or_not():
    iris = load_iris()
    X, y = iris.data[:, 2:], iris.target
    fig, (left, right) = plt.subplots(1, 2, figsize=WIDE, sharey=True)
    scatter_classes(left, X, y, iris.target_names)
    right.scatter(X[:, 0], X[:, 1], s=7, facecolor="white", edgecolor="0.0", linewidth=0.5)
    left.set(xlabel="petal length (cm)", ylabel="width (cm)", title="with answers", ylim=(0, 3.9), yticks=[0, 1, 2])
    right.set(xlabel="petal length (cm)", title="without")
    left.legend(loc="upper left", borderaxespad=0, handletextpad=0.1)
    save(fig, "mlpython_label_or_not")


def line_fit():
    ads = pd.read_csv(slide_data.path("Advertising.csv"))
    line = LinearRegression().fit(ads[["TV"]], ads["Sales"])
    x = pd.DataFrame({"TV": [0, 300]})
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(ads["TV"], ads["Sales"], "o", color="0.55", markersize=2, linestyle="none")
    ax.plot(x["TV"], line.predict(x), color="0.0", linestyle="-")
    ax.set(xlabel="TV budget", ylabel="sales", xlim=(0, 310))
    save(fig, "mlpython_line_fit")


def logistic_curve():
    df = pd.read_csv(slide_data.path("diabetes.csv"))
    model = LogisticRegression().fit(df[["Glucose"]], df["Outcome"])
    x = pd.DataFrame({"Glucose": np.linspace(40, 200, 200)})
    known = df[df["Glucose"] > 0]
    jitter = np.random.default_rng(0).uniform(-0.04, 0.04, len(known))
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(known["Glucose"], known["Outcome"] + jitter, "|", color="0.6", markersize=3, linestyle="none")
    ax.plot(x["Glucose"], model.predict_proba(x)[:, 1], color="0.0", linestyle="-")
    ax.axhline(0.5, color="0.4", linewidth=0.6, linestyle=":")
    ax.set(xlabel="glucose", ylabel="p(diabetes)", yticks=[0, 0.5, 1], xlim=(40, 200))
    save(fig, "mlpython_logistic_curve")


def regions(ax, model, X):
    lo, hi = X.min(axis=0) - 0.3, X.max(axis=0) + 0.3
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    z = model.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.pcolormesh(gx, gy, z, cmap=SHADES, vmin=0, vmax=2, shading="auto", rasterized=True)
    ax.contour(gx, gy, z, levels=[0.5, 1.5][:int(z.max())], colors="0.0", linewidths=0.6, linestyles="-")
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])


def boundaries():
    iris = load_iris()
    X, y = iris.data[:, 2:], iris.target
    models = [("logistic", LogisticRegression()), ("5 neighbours", KNeighborsClassifier(5)),
              ("tree", DecisionTreeClassifier(max_depth=2, random_state=0))]
    fig, axes = plt.subplots(1, 3, figsize=WIDE)
    for ax, (name, model) in zip(axes, models):
        regions(ax, model.fit(X, y), X)
        scatter_classes(ax, X, y, size=5)
        ax.set_title(name)
    save(fig, "mlpython_boundaries")


def k_boundary():
    X, y = make_moons(400, noise=0.35, random_state=2)
    a, _, c, _ = train_test_split(X, y, test_size=0.5, random_state=0)
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    for ax, k in zip(axes, [1, 150]):
        regions(ax, KNeighborsClassifier(k).fit(a, c), a)
        scatter_classes(ax, a, c, size=7)
        ax.set_title(f"K = {k}")
    axes[0].set(xlabel="x1", ylabel="x2")
    axes[1].set(xlabel="x1")
    save(fig, "mlpython_k_boundary")


def clusters():
    X = load_iris().data[:, 2:]
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
    fig, ax = plt.subplots(figsize=BESIDE)
    scatter_classes(ax, X, km.labels_)
    ax.plot(*km.cluster_centers_.T, "X", color="0.0", markeredgecolor="white", markersize=8, linestyle="none")
    ax.set(xlabel="petal length", ylabel="petal width")
    save(fig, "mlpython_clusters")


def grasp_split():
    df = make_grasps()
    return df, train_test_split(df[NUMERIC + CATEGORY], df["held"], test_size=0.25, random_state=42,
                                stratify=df["held"])


def grasp_pipe():
    prep = ColumnTransformer([("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(), CATEGORY)])
    return Pipeline([("prep", prep), ("model", KNeighborsClassifier())])


def grasp_data():
    df, _ = grasp_split()
    part = df[df["surface"] == "metal"]
    fig, ax = plt.subplots(figsize=BESIDE)
    for value, name, marker, face in [(1, "holds", "o", "white"), (0, "slips", "x", "0.0")]:
        rows = part[part["held"] == value]
        ax.scatter(rows["force_n"], rows["mass_g"] / 1000, s=9, marker=marker, facecolor=face,
                   edgecolor="0.0" if marker == "o" else None, linewidth=0.6, label=name)
    ax.set(xlabel="grip force (N), metal", ylabel="mass (kg)", ylim=(0, 2.7), yticks=[0, 1, 2])
    ax.legend(ncol=2, loc="upper center", borderaxespad=0, handletextpad=0.1, columnspacing=0.8)
    save(fig, "mlpython_grasp_data")


def grid_curve():
    _, (X_train, _, y_train, _) = grasp_split()
    ks = [1, 5, 15, 45]
    grid = GridSearchCV(grasp_pipe(), {"model__n_neighbors": ks}, cv=5, return_train_score=True)
    grid.fit(X_train, y_train)
    fig, ax = plt.subplots(figsize=(3.0, LOW))
    ax.plot(ks, grid.cv_results_["mean_train_score"], "s--", color="0.45", label="training")
    ax.plot(ks, grid.cv_results_["mean_test_score"], "o-", color="0.0", label="cross validation")
    ax.set_xscale("log")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set(xlabel="number of neighbours", ylabel="accuracy", ylim=(0.88, 1.01))
    ax.legend(loc="upper right", borderaxespad=0)
    save(fig, "mlpython_grid_curve")


def importance():
    _, (X_train, X_test, y_train, y_test) = grasp_split()
    best = grasp_pipe().fit(X_train, y_train)
    imp = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=42)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.barh(X_test.columns[order], imp.importances_mean[order], color="0.7", edgecolor="0.0", linewidth=0.6)
    ax.set(xlabel="drop in accuracy", xticks=[0, 0.1])
    save(fig, "mlpython_importance")


if __name__ == "__main__":
    for draw in (label_or_not, line_fit, logistic_curve, boundaries, k_boundary, clusters, grasp_data, grid_curve,
                 importance):
        draw()
