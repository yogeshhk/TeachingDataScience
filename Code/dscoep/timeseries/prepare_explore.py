"""
DSCoEP, preparing and exploring a time series: the figures and worked numbers behind
LaTeX/timeseries_{missing,smoothing,decomposition,stationarity,autocorrelation,explore_wrapup}.tex.

The robot week is simulated (made by sensor_data_intro.py). The Melbourne temperatures are real
(Code/ml/data/daily-minimum-temperatures-in-me.csv).

  out/dscoep_ts_prep_*.png   the figures (the slides use copies in LaTeX/images/)

Needs statsmodels. Run: conda activate genai && python prepare_explore.py
"""
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller

from sensor_data_intro import GREY, MELBOURNE, OUT_DIR, make_robot_week, save


def day_axis(ax, fmt="%a"):
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def fill_three_ways(gappy):
    """Last value carried forward, straight line, and the same time on the day before."""
    return {"last value": gappy.ffill(), "straight line": gappy.interpolate(),
            "same time yesterday": gappy.fillna(gappy.shift(288))}


def fig_fill(full):
    """Delete a short and a long block ourselves, so the true values are known."""
    cases = [("50 minutes missing", "2027-01-07 10:00", "2027-01-07 10:45", "2027-01-07 08:00", "2027-01-07 13:00"),
             ("8 hours missing", "2027-01-07 11:00", "2027-01-07 18:55", "2027-01-07 07:00", "2027-01-07 23:00")]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8), sharey=True)
    styles = {"last value": ("k:", 1.6), "straight line": ("k--", 1.4), "same time yesterday": ("k-", 0.8)}
    for ax, (title, a, b, lo, hi) in zip(axes, cases):
        gappy = full.copy()
        gappy[a:b] = np.nan
        ax.plot(full[lo:hi].index, full[lo:hi], ".", color="0.65", ms=3, label="true readings")
        for name, filled in fill_three_ways(gappy).items():
            ax.plot(filled[a:b].index, filled[a:b], styles[name][0], lw=styles[name][1], label=name)
            print("fill, %s, %s: mean absolute error %.2f" % (title, name, (filled - full)[a:b].abs().mean()))
        ax.set(title=title, xlabel="7 January 2027")
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1 if "50" in title else 4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].set_ylabel("motor temp (deg C)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT_DIR, "dscoep_ts_prep_fill.png"))
    plt.close(fig)


def fig_resample(temp):
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3), sharey=True)
    for ax, (title, rule) in zip(axes, [("every 5 minutes", None), ("hourly mean", "1h"), ("daily mean", "1D")]):
        s = temp if rule is None else temp.resample(rule).mean()
        ax.plot(s.index, s, "ko-" if rule == "1D" else "k-", lw=0.6 if rule is None else 1, ms=3)
        ax.set_title("%s: %d points" % (title, len(s)))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    axes[0].set_ylabel("motor temp (deg C)")
    save(fig, "prep_resample")


def fig_windows(temp):
    part = temp["2027-01-04":"2027-01-06 09:00"]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
    for ax, w, name in zip(axes, (3, 24, 288), ("15 minutes", "2 hours", "24 hours")):
        ax.plot(part.index, part, "-", color="0.75", lw=0.5)
        ax.plot(part.index, part.rolling(w).mean(), "k-", lw=1.3)
        ax.set_title("window %s (%d readings)" % (name, w), fontsize=8)
        day_axis(ax)
    axes[0].set_ylabel("motor temp (deg C)")
    save(fig, "prep_windows")


def fig_delay():
    y = np.array([20.0] * 6 + [30.0] * 10)
    s = pd.Series(y, index=range(1, 17))
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    ax.plot(s, "-", color="0.65", lw=3, label="reading", drawstyle="steps-mid")
    ax.plot(s.rolling(5).mean(), "ko-", ms=4, label="5 readings, looking back")
    ax.plot(s.rolling(5, center=True).mean(), "ks--", ms=4, mfc="white", label="5 readings, centred")
    ax.set(xlabel="reading number", ylabel="temp (deg C)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "prep_delay")
    print("delay: looking back\n", s.rolling(5).mean().tolist(), "\ncentred\n", s.rolling(5, center=True).mean().tolist())


def fig_ewm(temp):
    part = temp["2027-01-04 06:00":"2027-01-04 18:00"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    for ax, a in zip(axes, (0.5, 0.05)):
        ax.plot(part.index, part, ".", color="0.65", ms=3, label="readings")
        ax.plot(part.index, part.ewm(alpha=a, adjust=False).mean(), "k-", lw=1.3, label="smoothed")
        ax.set_title("alpha = %s" % a)
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("motor temp (deg C)")
    save(fig, "prep_ewm")


def fig_decompose(hourly):
    parts = seasonal_decompose(hourly, period=24)
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 3.7), sharex=True)
    for ax, (name, y) in zip(axes, [("hourly mean", hourly), ("trend", parts.trend), ("season", parts.seasonal),
                                    ("rest", parts.resid)]):
        ax.plot(y.index, y, "k-", lw=0.9)
        ax.set_ylabel(name)
    axes[3].axhline(0, color=GREY, lw=0.6)
    axes[3].set_ylim(-2, 2)
    axes[1].set_ylim(38, 46)
    day_axis(axes[3])
    fig.align_ylabels()
    save(fig, "prep_decompose")
    print("decompose: trend per day %.2f, season %.1f to %.1f, rest sd %.2f"
          % (np.polyfit(np.arange(parts.trend.notna().sum()) / 24, parts.trend.dropna(), 1)[0],
             parts.seasonal.min(), parts.seasonal.max(), parts.resid.std()))


def fig_melbourne():
    s = pd.read_csv(MELBOURNE, parse_dates=["Date"], index_col="Date")["Temperature"].resample("MS").mean()
    parts = seasonal_decompose(s, period=12)
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 3.2), sharex=True)
    for ax, (name, y) in zip(axes, [("monthly", s), ("trend", parts.trend), ("season", parts.seasonal)]):
        ax.plot(y.index, y, "k-", lw=1)
        ax.set_ylabel(name)
    axes[1].set_ylim(9, 14)
    save(fig, "prep_melbourne")
    print("melbourne: trend %.1f to %.1f, season %.1f to %.1f, rest sd %.2f"
          % (parts.trend.min(), parts.trend.max(), parts.seasonal.min(), parts.seasonal.max(), parts.resid.std()))


def fig_stationary():
    rng = np.random.default_rng(5)
    t = np.arange(200)
    e = rng.normal(0, 1, 200)
    cases = {"A: level and spread steady": e, "B: level climbs": 0.04 * t + e - 4,
             "C: repeating pattern": 3 * np.sin(2 * np.pi * t / 50) + 0.6 * e, "D: spread grows": e * (0.2 + t / 60)}
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.1), sharex=True, sharey=True)
    for ax, (name, y) in zip(axes.flat, cases.items()):
        ax.plot(t, y, "k-", lw=0.7)
        ax.axhline(0, color=GREY, lw=0.7, ls="--")
        ax.set_title(name)
    for ax in axes[1]:
        ax.set_xlabel("time step")
    save(fig, "prep_stationary")


def fig_diff(hourly):
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 3.4), sharex=True)
    for ax, (name, y) in zip(axes, [("hourly", hourly), ("diff(1)", hourly.diff()), ("diff(24)", hourly.diff(24))]):
        ax.plot(y.index, y, "k-", lw=0.9)
        ax.set_ylabel(name)
    for ax in axes[1:]:
        ax.axhline(0, color=GREY, lw=0.7, ls="--")
        ax.set_ylim(-3, 3)
    day_axis(axes[2])
    fig.align_ylabels()
    save(fig, "prep_diff")


def fig_lag(hourly):
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5), sharey=True)
    for ax, k in zip(axes, (1, 6, 12)):
        ax.plot(hourly.shift(k), hourly, "k.", ms=3)
        ax.set(title="lag %d: r = %.2f" % (k, acf(hourly, nlags=24)[k]), xlabel="reading %d h earlier" % k)
    axes[0].set_ylabel("reading now")
    save(fig, "prep_lag")


def fig_acf(hourly):
    rest = seasonal_decompose(hourly, period=24).resid.dropna()
    cases = [("motor temperature", hourly), ("after diff(24)", hourly.diff(24).dropna()), ("rest", rest)]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.4), sharey=True)
    for ax, (name, y) in zip(axes, cases):
        r = acf(y, nlags=48)
        ax.vlines(range(49), 0, r, color="k", lw=1)
        ax.plot(range(49), r, "k.", ms=2.5)
        band = 1.96 / np.sqrt(len(y))
        ax.axhspan(-band, band, fc="0.85", ec="0.5", ls="--", lw=0.6, zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set(title=name, xlabel="lag (hours)", xticks=(0, 12, 24, 36, 48), ylim=(-1.05, 1.05))
        print("acf %s: n %d band %.2f" % (name, len(y), band), {k: round(r[k], 2) for k in (1, 6, 12, 24, 48)})
    axes[0].set_ylabel("autocorrelation")
    save(fig, "prep_acf")


def worked_numbers(full, temp, hourly):
    noise12 = full.resample("1h").mean()
    truth = parts.trend + parts.season
    print("noise: one reading in 12, %.2f; mean of 12, %.2f"
          % ((full - truth)[::12].std(), (noise12 - truth.resample("1h").mean()).std()))
    for name, y in [("hourly", hourly), ("diff1", hourly.diff().dropna()), ("diff24", hourly.diff(24).dropna())]:
        print("adf %s: p = %.4f; halves mean %.2f %.2f sd %.2f %.2f" % (
            name, adfuller(y, result_object=True).pvalue, y[:len(y) // 2].mean(), y[len(y) // 2:].mean(),
            y[:len(y) // 2].std(), y[len(y) // 2:].std()))


if __name__ == "__main__":
    parts, temp = make_robot_week()
    full = parts.sum(axis=1).round(1)
    hourly = temp.asfreq("5min").interpolate().resample("1h").mean()      # fill first, then average
    skipped = temp.resample("1h").mean()                                  # the gap left as it is
    rest = seasonal_decompose(skipped, period=24).resid
    print("gap not filled: largest rest %.2f at %s; filled: %.2f" % (
        rest.max(), rest.idxmax(), seasonal_decompose(hourly, period=24).resid.abs().max()))
    worked_numbers(full, temp, hourly)
    fig_fill(full)
    fig_resample(temp)
    fig_windows(temp)
    fig_delay()
    fig_ewm(temp)
    fig_decompose(hourly)
    fig_melbourne()
    fig_stationary()
    fig_diff(hourly)
    fig_lag(hourly)
    fig_acf(hourly)
