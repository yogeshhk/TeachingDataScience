"""
DSCoEP, patterns and similarity: the data, figures and worked numbers behind
LaTeX/timeseries_{distance,warping,sax,motifs,similarity_wrapup}.tex.

All data is simulated: the current of a gripper motor on a robot arm that picks parts, 20 readings a second.

  data/robot_arm_current.csv   24 pick cycles in a row; in one of them the part slips
  data/robot_arm_picks.csv     60 single picks of three kinds at different speeds, one row for each pick
  out/dscoep_ts_ps_*.png       the figures (the slides use copies in LaTeX/images/)

Run: conda activate genai && python pattern_similarity.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import stumpy
from scipy.stats import norm

from sensor_data_intro import DATA_DIR, save

ARM_CSV = os.path.join(DATA_DIR, "robot_arm_current.csv")
PICKS_CSV = os.path.join(DATA_DIR, "robot_arm_picks.csv")
M = 80                                                      # window: 4 seconds, about one pick
KINDS = ["good", "slip", "miss"]


# ---- Data -----------------------------------------------------------------------
def pick(n, kind="good"):
    """Current (A) during one pick of n readings: close the gripper, hold the part, open."""
    u = np.linspace(0, 1, n)

    def bump(centre, width, height):
        return height * np.exp(-0.5 * ((u - centre) / width) ** 2)

    def plateau(start, end, height):
        return height / (1 + np.exp(-(u - start) / 0.02)) / (1 + np.exp((u - end) / 0.02))

    close, reopen = bump(0.2, 0.05, 1.6), bump(0.85, 0.05, 0.9)
    if kind == "slip":                                      # the part falls: current drops, gripper grabs again
        return 0.3 + close + plateau(0.2, 0.42, 0.8) + bump(0.58, 0.04, 1.3) + reopen
    if kind == "miss":                                      # nothing to hold
        return 0.3 + close + reopen
    return 0.3 + close + plateau(0.2, 0.75, 0.8) + reopen


def make_arm(seed=4, cycles=24, slip_at=15):
    rng = np.random.default_rng(seed)
    parts, starts, n = [], [], 0
    for i in range(cycles):
        load = rng.uniform(0.85, 1.15)
        one = np.concatenate([load * pick(M, "slip" if i == slip_at else "good"), np.full(rng.integers(8, 25), 0.3)])
        starts.append(n)
        parts.append(one)
        n += len(one)
    y = np.concatenate(parts)
    y = y + rng.normal(0, 0.04, n)
    return pd.DataFrame({"seconds": np.arange(n) / 20, "current": y.round(3)}), starts, slip_at


def make_picks(seed=8, each=20, length=100):
    """Picks at different speeds and start times, all stored in rows of the same length."""
    rng = np.random.default_rng(seed)
    rows = []
    for kind in KINDS:
        for _ in range(each):
            n = int(rng.integers(50, 91))
            before = int(rng.integers(0, length - n + 1))
            y = np.concatenate([np.full(before, 0.3), pick(n, kind), np.full(length - n - before, 0.3)])
            rows.append([kind] + (y + rng.normal(0, 0.05, length)).round(2).tolist())
    df = pd.DataFrame(rows, columns=["kind"] + ["t%d" % i for i in range(length)])
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


# ---- Methods ---------------------------------------------------------------------
def znorm(y):
    return (y - y.mean()) / y.std()


def dtw_table(a, b):
    """D[i, j]: cheapest way to match the first i values of a with the first j values of b."""
    D = np.full((len(a) + 1, len(b) + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    return D


def dtw_path(D):
    i, j = D.shape[0] - 1, D.shape[1] - 1
    path = [(i - 1, j - 1)]
    while (i, j) != (1, 1):
        i, j = min([(i - 1, j - 1), (i - 1, j), (i, j - 1)], key=lambda p: D[p])
        path.append((i - 1, j - 1))
    return path[::-1]


def sax(y, segments, letters):
    means = znorm(y).reshape(segments, -1).mean(axis=1)
    cuts = norm.ppf(np.arange(1, letters) / letters)
    return "".join("abcdefgh"[k] for k in np.searchsorted(cuts, means)), means, cuts


# ---- Figures ----------------------------------------------------------------------
def fig_arm(df, starts, slip):
    fig, ax = plt.subplots(figsize=(6.4, 2.1))
    ax.plot(df.seconds, df.current, "k-", lw=0.8)
    ax.set(xlabel="time (s)", ylabel="current (A)", xlim=(0, df.seconds.iloc[-1]), ylim=(0, 3))
    save(fig, "ps_arm")


def fig_pointwise():
    a = pick(60)
    b, shifted = a * 0.8 + 0.6, np.concatenate([np.full(6, 0.3), a[:54]])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
    for ax, other, title in zip(axes, (b, shifted), ("same shape, another level", "same shape, a little later")):
        ax.vlines(range(60), np.minimum(a, other), np.maximum(a, other), color="0.75", lw=1.2)
        ax.plot(a, "k-", lw=1.3)
        ax.plot(other, "k--", lw=1.3)
        ax.set(title=title, xlabel="reading")
    axes[0].set_ylabel("current (A)")
    save(fig, "ps_pointwise")
    for name, other in (("level", b), ("shifted", shifted)):
        print("%-8s euclid %.2f, after z-norm %.2f" % (name, np.linalg.norm(a - other),
                                                      np.linalg.norm(znorm(a) - znorm(other))))


def fig_znorm():
    a, b = pick(80), 0.5 * pick(80) + 1.2
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.1))
    for ax, f, title in zip(axes, (lambda y: y, znorm), ("as measured", "z-normalised")):
        ax.plot(f(a), "k-", lw=1.6, label="arm A")
        ax.plot(f(b), "--", color="0.45", lw=2.4 if f is znorm else 1.6, dashes=(2, 2), label="arm B")
        ax.set(title=title, xlabel="reading")
    axes[0].set_ylabel("current (A)")
    axes[0].legend(fontsize=8)
    save(fig, "ps_znorm")


def fig_warping():
    n = 60
    a, b = znorm(pick(50)), znorm(np.concatenate([np.full(5, 0.3), pick(55)]))
    a = np.concatenate([a, np.full(n - 50, a[-1])])
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    pairs = [[(i, i) for i in range(n)], dtw_path(dtw_table(a, b))]
    for ax, pp, title in zip(axes, pairs, ("Euclidean: same moment", "DTW: same part of the shape")):
        for i, j in pp[::2]:
            ax.plot([i, j], [a[i] + 4.5, b[j]], "-", color="0.7", lw=0.7)
        ax.plot(a + 4.5, "k-", lw=1.4)
        ax.plot(b, "k--", lw=1.4)
        ax.set(title=title, xlabel="reading", yticks=[])
    save(fig, "ps_warping")


def fig_sax(df, starts):
    y = df.current.to_numpy()[starts[0]:starts[0] + M]
    word, means, cuts = sax(y, 8, 4)
    print("SAX word of the first pick:", word, means.round(2), cuts.round(2))
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.plot(znorm(y), "-", color="0.55", lw=1)
    for c in cuts:
        ax.axhline(c, color="k", ls=":", lw=0.9)
    for i, (v, letter) in enumerate(zip(means, word)):
        ax.plot([10 * i, 10 * i + 9], [v, v], "k-", lw=3)
        ax.text(10 * i + 4.5, 3.0, letter, ha="center", fontsize=12, weight="bold")
    edges = np.concatenate([[-1.7], cuts, [2.0]])
    for k in range(4):
        ax.text(81.5, (edges[k] + edges[k + 1]) / 2, "band " + "abcd"[k], fontsize=8, va="center")
    ax.set(xlabel="reading", ylabel="z-normalised", xlim=(-1, 91), ylim=(-1.7, 3.5))
    save(fig, "ps_sax")
    words = [sax(y, 8, 4)[0] for y in (df.current.to_numpy()[s:s + M] for s in starts)]
    print("words", pd.Series(words).value_counts().to_dict(), "slip:", words[15])


def fig_query(df, starts):
    y = df.current.to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(y, M)
    z = (windows - windows.mean(axis=1, keepdims=True)) / windows.std(axis=1, keepdims=True)
    d = np.linalg.norm(z - z[starts[0]], axis=1)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 2.9), sharex=True)
    axes[0].plot(df.seconds, y, "k-", lw=0.8)
    axes[0].axvspan(0, M / 20, color="0.8")
    axes[0].set(ylabel="current (A)", title="search for the grey pick")
    axes[1].plot(df.seconds[:len(d)], d, "k-", lw=0.9)
    axes[1].set(ylabel="distance", xlabel="start of the window (s)", xlim=(0, df.seconds.iloc[-1]), ylim=(0, None))
    save(fig, "ps_query")
    print("query distances at the other starts:", d[starts].round(1).tolist())


def matrix_profile(df, starts, slip):
    y = df.current.to_numpy(dtype=float)
    result = stumpy.stump(y, M)
    profile, nearest = result[:, 0].astype(float), result[:, 1].astype(int)
    lo, hi = int(profile.argmin()), int(profile.argmax())
    print("profile min %.2f at %d (partner %d), max %.2f at %d; slip starts at %d, median %.2f" % (
        profile[lo], lo, nearest[lo], profile[hi], hi, starts[slip], np.median(profile)))
    second = profile.copy()
    second[max(0, hi - M):hi + M] = 0
    print("largest value away from the slip: %.2f; readings %d, windows %d" % (second.max(), len(y), len(profile)))
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.1), sharex=True)
    t = df.seconds.to_numpy()
    axes[0].plot(t, y, "k-", lw=0.8)
    for s, name in ((lo, "motif"), (nearest[lo], "motif"), (hi, "discord")):
        axes[0].axvspan(t[s], t[s + M - 1], color="0.8" if name == "motif" else "0.55")
        axes[0].text(t[s] + 2, 3.05, name, ha="center", fontsize=8)
    axes[0].set(ylabel="current (A)", ylim=(0, 3.6))
    axes[1].plot(t[:len(profile)], profile, "k-", lw=1)
    axes[1].plot(t[[lo, nearest[lo]]], profile[[lo, nearest[lo]]], "ko", mfc="white", ms=6)
    axes[1].plot(t[hi], profile[hi], "k^", ms=7)
    axes[1].set(ylabel="matrix profile", xlabel="start of the window (s)", xlim=(0, t[-1]), ylim=(0, None))
    save(fig, "ps_profile")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.2), sharey=True)
    axes[0].plot(znorm(y[lo:lo + M]), "k-", lw=1.4, label="at %.0f s" % t[lo])
    axes[0].plot(znorm(y[nearest[lo]:nearest[lo] + M]), "k--", lw=1.2, label="at %.0f s" % t[nearest[lo]])
    axes[1].plot(znorm(y[hi:hi + M]), "k-", lw=1.4, label="at %.0f s" % t[hi])
    axes[1].plot(znorm(y[nearest[hi]:nearest[hi] + M]), "k--", lw=1.2, label="its nearest, at %.0f s" % t[nearest[hi]])
    axes[0].set(title="motif: the closest pair", xlabel="reading", ylabel="z-normalised")
    axes[1].set(title="discord: far from everything", xlabel="reading")
    for ax in axes:
        ax.legend(fontsize=7.5)
    save(fig, "ps_motif")
    copied = np.concatenate([y[:starts[5]], y[starts[slip]:starts[slip + 1]], y[starts[5]:]])
    p = stumpy.stump(copied, M)[:, 0].astype(float)
    print("slip and its pause copied to a second place: largest value %.2f" % p.max())
    for m in (20, 40, 80, 160, 320):
        p = stumpy.stump(y, m)[:, 0].astype(float)
        print("m %3d: discord at %.1f s (slip %.1f to %.1f s)" % (m, p.argmax() / 20, starts[slip] / 20,
                                                                (starts[slip] + M) / 20))


def fig_picks(df):
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.0), sharey=True)
    for ax, kind in zip(axes, KINDS):
        for row, style in zip(df[df.kind == kind].drop(columns="kind").to_numpy()[:3], ("k-", "k--", "k:")):
            ax.plot(row, style, lw=1)
        ax.set(title=kind, xlabel="reading")
    axes[0].set_ylabel("current (A)")
    save(fig, "ps_picks")


def nearest_example(df):
    y = np.array([znorm(r) for r in df.drop(columns="kind").to_numpy()])
    kind = df.kind.to_numpy()
    train, test = range(15), range(15, 60)
    print("training kinds", pd.Series(kind[:15]).value_counts().to_dict())
    for name, dist in (("Euclidean", lambda a, b: np.linalg.norm(a - b)), ("DTW", lambda a, b: dtw_table(a, b)[-1, -1])):
        guess = [kind[min(train, key=lambda j: dist(y[i], y[j]))] for i in test]
        print("%-10s %d of %d correct" % (name, sum(g == kind[i] for g, i in zip(guess, test)), len(test)))


if __name__ == "__main__":
    arm, starts, slip = make_arm()
    arm.to_csv(ARM_CSV, index=False)
    picks = make_picks()
    picks.to_csv(PICKS_CSV, index=False)
    fig_arm(arm, starts, slip)
    fig_pointwise()
    fig_znorm()
    fig_warping()
    fig_sax(arm, starts)
    fig_query(arm, starts)
    matrix_profile(arm, starts, slip)
    fig_picks(picks)
    nearest_example(picks)
    print(dtw_table([1, 3, 4, 1], [1, 1, 3, 4])[1:, 1:])
