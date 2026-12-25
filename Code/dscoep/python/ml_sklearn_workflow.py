"""Scikit-Learn workflow on a small synthetic robot gripper table.

Numbers quoted in LaTeX/ml_sklearn_workflow.tex come from this script.
"""

import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["mass_g", "width_mm", "force_n"]
CATEGORY = ["surface"]


def make_grasps(n=600, seed=42):
    """A grasp holds when friction times two-finger force beats the weight."""
    rng = np.random.default_rng(seed)
    mass = rng.uniform(50, 2000, n).round()
    width = rng.uniform(20, 80, n).round()
    force = rng.uniform(2, 40, n).round(1)
    surface = rng.choice(["rubber", "plastic", "metal"], n)
    mu = pd.Series(surface).map({"rubber": 0.9, "plastic": 0.5, "metal": 0.3}).to_numpy()
    margin = 2 * mu * force - (mass / 1000) * 9.81
    margin += rng.normal(0, 2.0, n)  # sensor and placement noise
    return pd.DataFrame({"mass_g": mass, "width_mm": width, "force_n": force,
                         "surface": surface, "held": (margin > 0).astype(int)})


def main():
    print("scikit-learn", sklearn.__version__)
    df = make_grasps()
    print(df.head().to_string())
    print(df.shape, df["held"].value_counts().to_dict())

    X, y = df[NUMERIC + CATEGORY], df["held"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)
    print(X_train.shape, X_test.shape)

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY),
    ])

    models = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "knn": KNeighborsClassifier(),
        "forest": RandomForestClassifier(random_state=42),
    }
    for name, model in models.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=5)
        print(f"{name:9s} {scores.mean():.3f} +/- {scores.std():.3f}")

    pipe = Pipeline([("prep", prep), ("model", KNeighborsClassifier())])
    grid = GridSearchCV(pipe, {"model__n_neighbors": [1, 5, 15, 45]}, cv=5)
    grid.fit(X_train, y_train)
    print(grid.best_params_, round(grid.best_score_, 3))
    print([round(float(s), 3) for s in grid.cv_results_["mean_test_score"]])
    print("knn test", round(grid.score(X_test, y_test), 3))

    best = grid.best_estimator_  # chosen by cross validation, not by test score

    imp = permutation_importance(best, X_test, y_test, n_repeats=20, random_state=42)
    for name, value in zip(X_test.columns, imp.importances_mean):
        print(f"{name:9s} {value:.3f}")

    path = os.path.join(tempfile.gettempdir(), "grasp_model.joblib")
    joblib.dump(best, path)
    loaded = joblib.load(path)
    new = pd.DataFrame([{"mass_g": 800, "width_mm": 40, "force_n": 12.0, "surface": "rubber"},
                        {"mass_g": 800, "width_mm": 40, "force_n": 12.0, "surface": "metal"}])
    print(loaded.predict(new), loaded.predict_proba(new)[:, 1].round(2))
    os.remove(path)


if __name__ == "__main__":
    main()
