"""
Draws the plots of the NumPy and SciPy slides (LaTeX/python_intro_numpy.tex, LaTeX/python_intro_scipy.tex).
Each plot uses the same data and the same code as the listing beside it on the slide.

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.signal import butter, sosfiltfilt
from sklearn.datasets import load_digits
from statsmodels.datasets import co2 as co2_source, sunspots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_style import plt, save

LOW = 1.36              # inches: the CheatSheet height limit, so that the text is not shrunk
BESIDE = (2.2, LOW)     # a picture beside text (see LaTeX/topic_helpers.tex)
plt.rcParams["hatch.linewidth"] = 0.5
plt.rcParams["hatch.color"] = "0.5"


def draw_grid(ax, title, picked):
    """The array arange(40).reshape(5, 8), with the picked cells hatched."""
    a = np.arange(40).reshape(5, 8)
    chosen = np.zeros(a.shape, dtype=bool)
    chosen[picked] = True
    for (r, c), value in np.ndenumerate(a):
        on = chosen[r, c]
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor="0.88" if on else "white", edgecolor="0.5",
                                   hatch="////" if on else None, linewidth=0.5))
        ax.text(c + 0.5, r + 0.54, value, ha="center", va="center", fontsize=6, fontweight="bold" if on else "normal",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if on else None)
    ax.set(xlim=(-0.05, 8.05), ylim=(5.05, -0.05), aspect="equal")
    ax.axis("off")
    ax.set_title(title, pad=3)


def slices():
    size = (3.3, 0.92)      # one CheatSheet column wide, so that the numbers print at 6 pt
    fig, axes = plt.subplots(1, 3, figsize=size)
    for ax, title, picked in zip(axes, ["a[2, -3]", "a[:3, :5]", "a[-2:, -3:]"],
                                 [np.s_[2, -3], np.s_[:3, :5], np.s_[-2:, -3:]]):
        draw_grid(ax, title, picked)
    save(fig, "numpy_slice_grid")
    fig, axes = plt.subplots(1, 3, figsize=size)
    for ax, title, picked in zip(axes, "ABC", [np.s_[1, 3:6], np.s_[:, 3], np.s_[1::2, ::3]]):
        draw_grid(ax, title, picked)
    save(fig, "numpy_slice_quiz")


def digit_image():
    img = load_digits().images[0]
    fig, ax = plt.subplots(figsize=(LOW, LOW))
    ax.imshow(img, vmin=0, vmax=16)
    for (r, c), value in np.ndenumerate(img):
        ax.text(c, r, int(value), ha="center", va="center", fontsize=6.5, color="white" if value > 8 else "black")
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(True)
    save(fig, "numpy_digit_image")


def random_pi():
    x, y = np.random.default_rng(1).random((2, 400))
    inside = x**2 + y**2 < 1
    angle = np.linspace(0, np.pi / 2, 100)
    fig, ax = plt.subplots(figsize=(LOW + 0.05, LOW))
    ax.plot(x[inside], y[inside], "o", color="0.0", markersize=1.6, linestyle="none")
    ax.plot(x[~inside], y[~inside], "x", color="0.45", markersize=3, linestyle="none", markeredgewidth=0.7)
    ax.plot(np.cos(angle), np.sin(angle), "-", color="0.0")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[0, 1], yticks=[0, 1])
    ax.spines[:].set_visible(True)
    save(fig, "numpy_random_pi")


def joint_response():
    def joint(t, y, g=9.81, L=0.5, c=0.5):
        angle, speed = y
        return [speed, -g / L * np.sin(angle) - c * speed]
    sol = solve_ivp(joint, (0, 10), [np.radians(90), 0], rtol=1e-8, t_eval=np.linspace(0, 10, 500))
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.axhline(0, color="0.7", linewidth=0.6, linestyle="-")
    ax.plot(sol.t, np.degrees(sol.y[0]))
    ax.set(xlabel="time (s)", ylabel="angle (degrees)", xlim=(0, 10), yticks=[-90, 0, 90])
    save(fig, "scipy_joint_response")


def co2_fit():
    table = co2_source.load_pandas().data.dropna()
    t = (table.index.year + (table.index.dayofyear - 1) / 365.25).to_numpy() - 1958
    co2 = table["co2"].to_numpy()

    def model(t, a, b, c, d, e):
        return a + b * t + c * t**2 + d * np.sin(2 * np.pi * t) + e * np.cos(2 * np.pi * t)
    p, _ = curve_fit(model, t, co2)
    fine = np.linspace(t[0], t[-1], 3000)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(1958 + t, co2, color="0.65", linestyle="-", linewidth=0.8, label="measured")
    ax.plot(1958 + fine, p[0] + p[1] * fine + p[2] * fine**2, color="0.0", linestyle="-", label="fitted trend")
    ax.set(ylabel="CO$_2$ (ppm)", xticks=[1960, 1980, 2000])
    ax.legend(loc="upper left", borderaxespad=0)
    save(fig, "scipy_co2_fit")


def two_minima():
    x = np.linspace(-6, 6, 400)
    def f(x): return x**2 + 10 * np.sin(x)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(x, f(x))
    for start, end, name in [(0, -1.306, "global"), (5, 3.837, "local")]:
        ax.plot(start, f(start), "o", color="0.0", markerfacecolor="white", markersize=5)
        ax.plot(end, f(end), "o", color="0.0", markersize=5)
        ax.text(end, f(end) - 5, name, ha="center", va="top", fontsize=7)
    ax.text(0.4, -7, "start", fontsize=7)
    ax.text(4.7, f(5) + 4, "start", fontsize=7, ha="right")
    ax.set(xlabel="x", ylabel="f(x)", ylim=(-28, 45), xlim=(-6, 6.3))
    save(fig, "scipy_two_minima")


def sunspot_fft():
    data = sunspots.load_pandas().data
    spots = data["SUNACTIVITY"].to_numpy()
    size = abs(rfft(spots - spots.mean()))
    freq = rfftfreq(len(spots), d=1)
    k = size.argmax()
    fig, ax = plt.subplots(figsize=(3.2, 1.2))
    ax.plot(data["YEAR"], spots, linewidth=0.7)
    for year in (1905, 2000):
        ax.annotate(str(year), (year, spots[year - 1700]), (year, 215), fontsize=7, ha="center",
                    arrowprops=dict(arrowstyle="->", linewidth=0.7))
    ax.set(xlabel="year", ylabel="sunspots", xticks=[1700, 1750, 1800, 1850, 1900, 1950], ylim=(0, 240))
    ax.tick_params(labelsize=7.6)       # the slide shows this one at 0.8 of the column
    save(fig, "scipy_sunspots")
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(freq, size / 1000, linewidth=0.9)
    ax.plot(freq[k], size[k] / 1000, "o", color="0.0")
    ax.annotate("11 years", (freq[k], size[k] / 1000), (0.17, 3.9), fontsize=7,
                arrowprops=dict(arrowstyle="->", linewidth=0.7))
    ax.set(xlabel="cycles per year", ylabel="size (thousands)", xlim=(0, 0.45), ylim=(0, 5), yticks=[0, 2, 4])
    save(fig, "scipy_sunspot_fft")


def lowpass():
    t = np.arange(1000) / 1000
    slow = np.sin(2 * np.pi * 3 * t)
    noisy = slow + 0.5 * np.sin(2 * np.pi * 50 * t)
    smooth = sosfiltfilt(butter(4, 10, fs=1000, output="sos"), noisy)
    fig, ax = plt.subplots(figsize=BESIDE)
    ax.plot(t, noisy, color="0.7", linestyle="-", linewidth=0.7, label="measured")
    ax.plot(t, smooth, color="0.0", linestyle="-", linewidth=1.6, label="filtered")
    ax.set(xlabel="time (s)", xlim=(0, 1), ylim=(-1.6, 2.6), xticks=[0, 0.5, 1], yticks=[-1, 0, 1])
    ax.legend(ncol=2, loc="upper center", borderaxespad=0, columnspacing=1, handlelength=1.2)
    save(fig, "scipy_lowpass")


if __name__ == "__main__":
    for draw in (slices, digit_image, random_pi, joint_response, co2_fit, two_minima, sunspot_fft, lowpass):
        draw()
