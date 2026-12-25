"""
DSCoEP, features over windows: the data, figures and worked numbers behind
LaTeX/timeseries_{windows,features_time,features_frequency,activity_recognition,features_wrapup}.tex.

All data is simulated: the vibration of a warehouse robot, and the acceleration of a phone at the waist of 20
invented people. How the people differ is written down once, in PERSON and make_person below.

  data/robot_vibration.csv     60 seconds of acceleration, 100 readings a second, three states of 20 seconds
  data/activity_features.csv   one row per window: person, activity and 12 features
  out/dscoep_ts_wf_*.png       the figures (the slides use copies in LaTeX/images/)

Run: conda activate genai && python window_features.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from sensor_data_intro import DATA_DIR, save

ROBOT_CSV = os.path.join(DATA_DIR, "robot_vibration.csv")
ACTIVITY_CSV = os.path.join(DATA_DIR, "activity_features.csv")
ACTIVITIES = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
STATES = ["parked", "driving", "loose wheel"]


# ---- The robot ------------------------------------------------------------------
def make_robot(seed=5, fs=100):
    rng = np.random.default_rng(seed)
    t = np.arange(20 * fs) / fs
    parked = rng.normal(0, 0.02, len(t))
    driving = 0.15 * np.sin(2 * np.pi * 20 * t) + rng.normal(0, 0.04, len(t))
    loose = 0.15 * np.sin(2 * np.pi * 4 * t + 1) + rng.normal(0, 0.04, len(t))
    return pd.DataFrame({"seconds": np.arange(60 * fs) / fs, "acc": np.concatenate([parked, driving, loose]).round(3),
                         "state": np.repeat(STATES, 20 * fs)})


def fig_robot(df):
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.0), gridspec_kw={"height_ratios": [1, 1]})
    axes[0].plot(df.seconds, df.acc, "k-", lw=0.25)
    for i, s in enumerate(STATES):
        axes[0].text(20 * i + 10, 0.33, s, ha="center", fontsize=8.5)
        axes[0].axvline(20 * i, color="k", ls="--", lw=0.7)
    axes[0].set(ylabel="acc (g)", ylim=(-0.32, 0.45), xlabel="time (s)", xlim=(0, 60))
    axes[1].plot(range(100), df.acc[2000:2100], "k-", lw=0.9, label="driving")
    axes[1].plot(range(110, 210), df.acc[4000:4100], "k-", lw=0.9)
    axes[1].text(50, 0.3, "driving, one second", ha="center", fontsize=8.5)
    axes[1].text(160, 0.3, "loose wheel, one second", ha="center", fontsize=8.5)
    axes[1].set(ylabel="acc (g)", ylim=(-0.32, 0.45), xticks=[])
    save(fig, "wf_robot")


def fig_windows():
    rng = np.random.default_rng(1)
    t = np.arange(400) / 100
    y = 0.4 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, 0.06, 400)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), sharey=True)
    for ax, step, title in zip(axes, (1.0, 0.5), ("No overlap", "Half overlap")):
        ax.plot(t, y, "k-", lw=0.7)
        for i in range(int((4 - 1) / step) + 1):
            h = -0.8 - 0.26 * (i % 2 if step < 1 else 0)
            ax.plot([i * step + 0.03, i * step + 0.97], [h, h], "k-", lw=9, solid_capstyle="butt")
            ax.text(i * step + 0.5, h - 0.01, str(i + 1), ha="center", va="center", fontsize=7, color="white")
        ax.set(title=title, xlabel="time (s)", ylim=(-1.35, 0.7), yticks=[])
    save(fig, "wf_windows")


def robot_features(df, fs=100, width=200):
    rows = []
    for start in range(0, len(df), width):
        w = df.acc.to_numpy()[start:start + width]
        power = np.abs(np.fft.rfft(w - w.mean())) ** 2
        rows.append({"state": df.state[start], "std": w.std(), "peak_hz": np.fft.rfftfreq(width, 1 / fs)[power.argmax()]})
    return pd.DataFrame(rows)


def fig_robot_features(df):
    f = robot_features(df)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    for state, mark, fill in zip(STATES, "osx", ("white", "0.6", "k")):
        part = f[f.state == state]
        axes[0].plot(part.index, part["std"], "k" + mark, mfc=fill, ms=5, label=state)
        axes[1].plot(part["std"], part.peak_hz, "k" + mark, mfc=fill, ms=5, label=state)
    axes[0].set(title="standard deviation of each window", xlabel="window number", ylabel="g", ylim=(0, 0.16))
    axes[1].set(title="two features together", xlabel="standard deviation (g)", ylabel="strongest frequency (Hz)")
    axes[0].legend(fontsize=7.5, loc="lower right")
    save(fig, "wf_robot_features")
    print(f.groupby("state").agg(["min", "max"]).round(3).to_string())


def fig_sines():
    t = np.arange(200) / 100
    a, b = np.sin(2 * np.pi * 2 * t), 0.5 * np.sin(2 * np.pi * 9 * t)
    fig = plt.figure(figsize=(6.4, 2.6))
    for i, (y, name) in enumerate([(a, "2 Hz, height 1"), (b, "9 Hz, height 0.5"), (a + b, "sum: what the sensor sees")]):
        ax = fig.add_subplot(3, 2, 2 * i + 1)
        ax.plot(t, y, "k-", lw=0.9)
        ax.set(ylim=(-1.7, 1.7), yticks=[], title=name)
        ax.title.set_fontsize(8)
        ax.set_xticks([0, 1, 2] if i == 2 else [])
    ax.set_xlabel("time (s)")
    ax = fig.add_subplot(1, 2, 2)
    height = 2 * np.abs(np.fft.rfft(a + b)) / 200
    freq = np.fft.rfftfreq(200, 0.01)
    ax.vlines(freq[:41], 0, height[:41], color="k", lw=1.6)
    ax.set(title="spectrum of the sum", xlabel="frequency (Hz)", ylabel="height", ylim=(0, 1.1))
    save(fig, "wf_sines")


def fig_robot_spectrum(df):
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.2), sharey=True)
    for i, (ax, state) in enumerate(zip(axes, STATES)):
        w = df.acc.to_numpy()[2000 * i:2000 * i + 200]
        ax.plot(np.fft.rfftfreq(200, 0.01), 2 * np.abs(np.fft.rfft(w - w.mean())) / 200, "k-", lw=1)
        ax.set(title=state, xlabel="frequency (Hz)")
    axes[0].set_ylabel("height (g)")
    save(fig, "wf_robot_spectrum")


# ---- Human activity recognition, simulated ----------------------------------------
# Every person has a habit of their own, drawn once: (average, spread between people)
PERSON = {"steps": (1.9, 0.15),       # steps per second when walking on the flat
          "strength": (1.0, 0.20),    # how hard the steps are, 1 is average
          "knock": (0.4, 0.12),       # share of the second wave: soft or hard landing
          "lean": (0.0, 8.0),         # how the phone sits on the belt, forwards, in degrees
          "side": (0.0, 8.0),         # the same, sideways
          "sit": (12.0, 8.0)}         # how far the person leans back when sitting, in degrees
# (step rate, step height in g, second wave), each relative to the person's own habit
GAIT = {"walking": (1.0, 0.25, 1.0), "upstairs": (0.9, 0.25, 0.75), "downstairs": (1.05, 0.35, 1.5)}


def make_person(rng, spread=1.0):
    """spread=0 gives everybody the average habit."""
    return {name: average + spread * rng.normal(0, sd) for name, (average, sd) in PERSON.items()}


def record(rng, who, activity, seconds=60, fs=50):
    """Acceleration in g along x (up), y (sideways) and z (forwards) for one activity of one person."""
    n = seconds * fs
    t = np.arange(n) / fs
    slow = 2 * np.pi * t / seconds                                  # nobody is perfectly even for a minute
    lean = who["lean"] + 2 * np.sin(slow + rng.uniform(0, 6))
    side = who["side"] + 2 * np.sin(slow + rng.uniform(0, 6))
    if activity == "sitting":
        lean = lean + who["sit"]
    if activity == "lying":
        lean, side = lean + 90 + rng.normal(0, 10), side + rng.normal(0, 30)
    lean, side = np.radians(lean), np.radians(side)
    acc = np.stack([np.cos(lean) * np.cos(side), np.sin(side) * np.cos(lean), np.sin(lean)], axis=1)
    if activity in GAIT:
        rate, height, knock = GAIT[activity]
        rate = rate * who["steps"] * (1 + 0.05 * np.sin(3 * slow + rng.uniform(0, 6)))
        height = height * who["strength"] * (1 + 0.1 * np.sin(2 * slow + rng.uniform(0, 6)))
        phase = 2 * np.pi * np.cumsum(rate) / fs + rng.uniform(0, 6)
        acc[:, 0] += height * (np.sin(phase) + knock * who["knock"] * np.sin(2 * phase + 1))
        acc[:, 1] += 0.4 * height * np.sin(phase / 2)               # left and right: half the step rate
        acc[:, 2] += 0.5 * height * np.sin(phase + 1.5)
        return acc + rng.normal(0, 0.05, acc.shape)
    return acc + rng.normal(0, 0.01, acc.shape)


def make_activity(seed=11, people=20, spread=1.0, width=128, step=64):
    rng = np.random.default_rng(seed)
    acc, label, person = [], [], []
    for who in range(1, people + 1):
        habit = make_person(rng, spread)
        for k, activity in enumerate(ACTIVITIES):
            y = record(rng, habit, activity)
            for start in range(0, len(y) - width + 1, step):
                acc.append(y[start:start + width])
                label.append(k)
                person.append(who)
    return np.array(acc), np.array(label), np.array(person)


def activity_features(acc, label, person, fs=50):
    """acc has the shape (windows, readings, axes)."""
    size = np.sqrt((acc ** 2).sum(axis=2))                          # length of the acceleration vector
    spectrum = np.abs(np.fft.rfft(size - size.mean(axis=1, keepdims=True), axis=1)) ** 2
    freq = np.fft.rfftfreq(acc.shape[1], 1 / fs)
    f = {"person": person, "activity": np.array(ACTIVITIES)[label]}
    for i, axis in enumerate("xyz"):
        f["mean_" + axis] = acc[:, :, i].mean(axis=1)
        f["std_" + axis] = acc[:, :, i].std(axis=1)
    f["size_mean"], f["size_std"] = size.mean(axis=1), size.std(axis=1)
    f["size_range"] = np.ptp(size, axis=1)
    f["peak_hz"] = freq[spectrum.argmax(axis=1)]
    f["power_low"] = spectrum[:, freq <= 3].sum(axis=1) / 1000
    f["power_high"] = spectrum[:, freq > 3].sum(axis=1) / 1000
    return pd.DataFrame(f).round(4)


def fig_activity_signals(acc, label, person):
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.1), sharex=True, sharey=True)
    t = np.arange(128) / 50
    for i, ax in enumerate(axes.flat):
        w = acc[np.flatnonzero((label == i) & (person == 1))[5]]
        for k, style in enumerate(["k-", "k--", "k:"]):
            ax.plot(t, w[:, k], style, lw=1, label="xyz"[k])
        ax.set_title(ACTIVITIES[i])
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("acc (g)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(os.path.dirname(DATA_DIR), "out", "dscoep_ts_wf_activity_signals.png"))
    plt.close(fig)


def fig_activity_features(f):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, col, name in zip(axes, ("size_std", "mean_x"), ("how strongly it shakes (std of size, g)", "how the phone is held (mean x, g)")):
        ax.boxplot([f.loc[f.activity == a, col] for a in ACTIVITIES], vert=False, showfliers=False, widths=0.6,
                   medianprops={"color": "k", "lw": 2})
        ax.set_yticklabels(ACTIVITIES if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(name)
    save(fig, "wf_activity_features")


def fig_confusion(matrix):
    share = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.imshow(share, cmap="Greys", vmin=0, vmax=1.3)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, "%d" % round(100 * share[i, j]), ha="center", va="center", fontsize=8.5,
                    color="white" if share[i, j] > 0.75 else "k")
    ax.set(xticks=range(6), yticks=range(6), xlabel="predicted", ylabel="actual")
    ax.set_xticklabels(ACTIVITIES, rotation=30, ha="right")
    ax.set_yticklabels(ACTIVITIES)
    save(fig, "wf_confusion")
    print(pd.DataFrame(100 * share, ACTIVITIES, ACTIVITIES).round(1).to_string())


def activity_study(f):
    X, y, person = f.drop(columns=["person", "activity"]), f["activity"], f["person"]
    print("windows", len(f), "people", person.nunique(), y.value_counts().to_dict())
    models = {"most common": DummyClassifier(), "tree, depth 4": DecisionTreeClassifier(max_depth=4, random_state=0),
              "3 nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(3)),
              "random forest": RandomForestClassifier(100, random_state=0, n_jobs=-1)}
    split_a = train_test_split(np.arange(len(f)), test_size=0.3, random_state=0)
    split_b = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, y, person))
    for name, model in models.items():
        out = []
        for train, test in (split_a, split_b):
            model.fit(X.iloc[train], y.iloc[train])
            out.append(accuracy_score(y.iloc[test], model.predict(X.iloc[test])))
        cv = [cross_val_predict(model, X, y, cv=KFold(5, shuffle=True, random_state=0)),
              cross_val_predict(model, X, y, cv=GroupKFold(5), groups=person)]
        print("%-22s one split: random %.3f, by person %.3f; five folds: random %.3f, by person %.3f"
              % ((name,) + tuple(out) + tuple(accuracy_score(y, p) for p in cv)))
    print("test people", sorted(person.iloc[split_b[1]].unique().tolist()))
    predicted = cv[1]                                               # random forest, by person
    fig_confusion(confusion_matrix(y, predicted, labels=ACTIVITIES))
    each = (predicted == y).groupby(person).mean().sort_values()
    print("per person: worst %.2f (%d), median %.2f, best %.2f (%d)" % (
        each.iloc[0], each.index[0], each.median(), each.iloc[-1], each.index[-1]))
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    ax.bar(range(len(each)), 100 * each, color="0.75", ec="k", lw=0.6)
    ax.axhline(100 * each.mean(), color="k", ls="--", lw=0.9)
    ax.set(xlabel="20 people, sorted", ylabel="correct (%)", ylim=(0, 100), xticks=[])
    save(fig, "wf_people")
    forest = RandomForestClassifier(100, random_state=0, n_jobs=-1).fit(X, y)
    print(pd.Series(forest.feature_importances_, X.columns).sort_values(ascending=False).round(2).to_string())
    for name, cols in {"time features only": [c for c in X if not c.startswith(("peak", "power"))],
                       "without mean_x,y,z": [c for c in X if c not in ("mean_x", "mean_y", "mean_z")]}.items():
        p = cross_val_predict(RandomForestClassifier(100, random_state=0, n_jobs=-1), X[cols], y, groups=person,
                              cv=GroupKFold(5))
        print("%s: by person %.3f" % (name, accuracy_score(y, p)))


if __name__ == "__main__":
    robot = make_robot()
    robot.to_csv(ROBOT_CSV, index=False)
    fig_robot(robot)
    fig_windows()
    fig_robot_features(robot)
    fig_sines()
    fig_robot_spectrum(robot)
    acc, label, person = make_activity()
    features = activity_features(acc, label, person)
    features.to_csv(ACTIVITY_CSV, index=False)
    fig_activity_signals(acc, label, person)
    fig_activity_features(features)
    activity_study(features)
    forest = RandomForestClassifier(100, random_state=0, n_jobs=-1)
    for spread in (0, 0.5, 1.5):                                    # control: 0 means everybody has the same habits
        other = activity_features(*make_activity(spread=spread))
        X, y, person = other.drop(columns=["person", "activity"]), other["activity"], other["person"]
        print("habits spread by a factor of %.1f: random %.3f, by person %.3f" % (
            spread, accuracy_score(y, cross_val_predict(forest, X, y, cv=KFold(5, shuffle=True, random_state=0))),
            accuracy_score(y, cross_val_predict(forest, X, y, cv=GroupKFold(5), groups=person))))
