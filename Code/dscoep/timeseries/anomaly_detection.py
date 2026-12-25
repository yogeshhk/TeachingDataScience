"""
DSCoEP, finding anomalies in a time series: the data, figures and worked numbers behind
LaTeX/timeseries_anomaly_{types,thresholds,rolling,residuals,wrapup}.tex.

Everything is simulated: two weeks of motor temperature, one value every 15 minutes. The first week is normal; four
events are put into the second week, so the right answers are known.

  data/robot_motor_faults.csv   time, motor_temp, event (empty when normal)
  out/dscoep_ts_an_*.png        the figures (the slides use copies in LaTeX/images/)

Needs statsmodels. Run: conda activate genai && python anomaly_detection.py
"""
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from sensor_data_intro import DATA_DIR, GREY, save

FAULTS_CSV = os.path.join(DATA_DIR, "robot_motor_faults.csv")
WEEK = 7 * 96                                             # readings in a week
EVENTS = ["spike", "night heat", "stuck", "slow rise"]


def make_faults(seed=21):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2027-01-04", periods=2 * WEEK, freq="15min", name="time")
    days = np.arange(len(index)) / 96
    temp = 40 + 0.1 * days + 6 * np.cos(2 * np.pi * (days - 15 / 24)) + rng.normal(0, 0.5, len(index))
    df = pd.DataFrame({"motor_temp": temp, "event": ""}, index=index)
    df.loc["2027-01-12 14:00":"2027-01-12 14:00", "event"] = "spike"
    df.loc["2027-01-13 02:00":"2027-01-13 03:45", "event"] = "night heat"
    df.loc["2027-01-14 09:00":"2027-01-14 13:00", "event"] = "stuck"
    df.loc["2027-01-16 12:00":, "event"] = "slow rise"
    df.loc[df.event == "spike", "motor_temp"] += 14
    df.loc[df.event == "night heat", "motor_temp"] += 7
    df.loc[df.event == "stuck", "motor_temp"] = df.loc["2027-01-14 09:00", "motor_temp"]
    rise = df.event == "slow rise"
    df.loc[rise, "motor_temp"] += np.linspace(0, 5, rise.sum())
    df["motor_temp"] = df.motor_temp.round(1)
    return df


def expected(df):
    """Holt-Winters fitted on the normal week, forecast over the second week."""
    fit = ExponentialSmoothing(df.motor_temp.iloc[:WEEK], trend="add", seasonal="add", seasonal_periods=96).fit()
    return fit.fittedvalues, fit.forecast(WEEK)


def rolling_score(y, window=8):
    """Distance from the mean of the readings just before this one, in their own standard deviations."""
    before = y.shift(1).rolling(window)
    return (y - before.mean()) / before.std()


def day_axis(ax, fmt="%a", step=1):
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def fig_two_weeks(df):
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.plot(df.index, df.motor_temp, "k-", lw=0.7)
    top = df.motor_temp.max() + 2
    for letter, event in zip("ABCD", EVENTS):
        span = df.index[df.event == event]
        ax.axvspan(span[0] - pd.Timedelta("1h"), span[-1] + pd.Timedelta("1h"), fc="0.85", ec="0.5", lw=0.5)
        ax.text(span[0] + (span[-1] - span[0]) / 2, top, letter, ha="center", fontweight="bold")
    ax.axvline(df.index[WEEK], color="k", ls="--", lw=0.8)
    ax.text(df.index[WEEK // 2], top, "normal week", ha="center", fontsize=8)
    ax.set(ylabel="motor temp (deg C)", ylim=(None, top + 3))
    day_axis(ax)
    save(fig, "an_weeks")


def fig_kinds():
    rng = np.random.default_rng(2)
    t = np.arange(192)
    base = 5 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 0.4, 192)
    cases = {"One strange value": base.copy(), "Normal value, wrong time": base.copy(),
             "Strange only as a group": base.copy()}
    marks = [np.array([110]), np.arange(128, 136), np.arange(100, 130)]
    cases["One strange value"][110] += 9
    cases["Normal value, wrong time"][marks[1]] = 4 + rng.normal(0, 0.4, 8)
    cases["Strange only as a group"][marks[2]] = cases["Strange only as a group"][100]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.1), sharey=True)
    for ax, (name, y), m in zip(axes, cases.items(), marks):
        ax.plot(t, y, "k-", lw=0.7)
        ax.plot(m, y[m], "ko", ms=3, mfc="white")
        ax.set_title(name, fontsize=8.5)
        ax.set_xlabel("time step")
    save(fig, "an_kinds")


def flags(df):
    normal, week2 = df.motor_temp.iloc[:WEEK], df.motor_temp.iloc[WEEK:]
    fitted, forecast = expected(df)
    noise = (normal - fitted).std()
    z = (week2 - normal.mean()) / normal.std()
    roll = rolling_score(df.motor_temp).iloc[WEEK:]
    residual = week2 - forecast
    raw = residual.abs() > 3 * noise
    result = {"limit 52": week2 > 52, "z-score": z.abs() > 3, "rolling": roll.abs() > 4,
              "no change": df.motor_temp.rolling(4).std().iloc[WEEK:] < 1e-6,
              "residual": raw, "residual, 2 of 2": raw & raw.shift(1, fill_value=False)}
    result["combined"] = result["limit 52"] | result["no change"] | result["residual, 2 of 2"]
    print("normal week: mean %.2f sd %.2f; z limits %.1f to %.1f; residual sd %.3f, limit %.2f" % (
        normal.mean(), normal.std(), normal.mean() - 3 * normal.std(), normal.mean() + 3 * normal.std(),
        noise, 3 * noise))
    return result, z, roll, residual, noise


def report(df, result):
    event = df.event.iloc[WEEK:]
    truth = event != ""
    print("anomalous readings:", truth.sum(), "of", len(truth))
    for name, f in result.items():
        tp, fp, fn = (f & truth).sum(), (f & ~truth).sum(), (~f & truth).sum()
        found = {e: "%d/%d" % (f[event == e].sum(), (event == e).sum()) for e in EVENTS}
        first = {e: (f[event == e].idxmax() - event[event == e].index[0]) / pd.Timedelta("1h")
                 for e in EVENTS if f[event == e].any()}
        print("%-17s tp %3d fp %2d fn %3d precision %.2f recall %.2f" % (name, tp, fp, fn, tp / max(tp + fp, 1), tp / (tp + fn)),
              found, "delay h", first)
        print("   false alarms at", [str(t)[5:16] for t in f.index[f & ~truth]][:12])


def fig_zscore(df, z, residual, noise):
    week2 = df.iloc[WEEK:]
    hit = z.abs() > 3
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(week2.index, week2.motor_temp, "k-", lw=0.7)
    ax.plot(week2.index[hit], week2.motor_temp[hit], "ko", ms=6, mfc="white", label="flagged")
    m, s = df.motor_temp.iloc[:WEEK].mean(), df.motor_temp.iloc[:WEEK].std()
    for k in (-3, 3):
        ax.axhline(m + k * s, color="k", ls="--", lw=0.8)
    ax.text(week2.index[340], m + 3 * s + 0.4, "mean + 3 standard deviations", fontsize=7.5)
    ax.text(week2.index[340], m - 3 * s + 0.4, "mean - 3 standard deviations", fontsize=7.5)
    ax.set_ylabel("motor temp (deg C)")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.08))
    day_axis(ax)
    save(fig, "an_zscore")


def fig_rolling(df, roll):
    week2 = df.motor_temp.iloc[WEEK:]
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.2), sharex=True)
    hit = roll.abs() > 4
    axes[0].plot(week2.index, week2, "k-", lw=0.7)
    axes[0].plot(week2.index[hit], week2[hit], "ko", ms=5, mfc="white", label="flagged")
    axes[0].set_ylabel("motor temp (deg C)")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[1].plot(roll.index, roll.clip(-15, 15), "k-", lw=0.7)
    for k in (-4, 4):
        axes[1].axhline(k, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("rolling score")
    day_axis(axes[1])
    fig.align_ylabels()
    save(fig, "an_rolling")


def fig_residual(df, residual, noise):
    week2 = df.motor_temp.iloc[WEEK:]
    hit = residual.abs() > 3 * noise
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 3.2), sharex=True)
    axes[0].plot(week2.index, week2 - residual, "--", color="0.5", lw=1.2, label="expected")
    axes[0].plot(week2.index, week2, "k-", lw=0.7, label="measured")
    axes[0].set_ylabel("motor temp (deg C)")
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)
    axes[0].set_ylim(32, 66)
    axes[1].plot(residual.index, residual, "k-", lw=0.7)
    axes[1].plot(residual.index[hit], residual[hit], "k.", ms=4)
    for k in (-3, 3):
        axes[1].axhline(k * noise, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("residual (deg C)")
    day_axis(axes[1])
    fig.align_ylabels()
    save(fig, "an_residual")


def fig_cusum(residual, noise):
    total, out = 0.0, []
    for r in residual:
        total = max(0.0, total + r - 0.5 * noise)
        out.append(total)
    s = pd.Series(out, index=residual.index)
    part = s["2027-01-15":]
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 2.7), sharex=True)
    axes[0].plot(part.index, residual[part.index], "k-", lw=0.7)
    axes[0].axhline(3 * noise, color="k", ls="--", lw=0.8)
    axes[0].set_ylabel("residual")
    axes[1].plot(part.index, part, "k-", lw=1)
    axes[1].axhline(8 * noise, color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("running sum")
    axes[1].set_ylim(0, 40)
    for ax in axes:
        ax.axvline(pd.Timestamp("2027-01-16 12:00"), color="0.4", ls=":", lw=1.2)
    day_axis(axes[1])
    fig.align_ylabels()
    save(fig, "an_cusum")
    start = pd.Timestamp("2027-01-16 12:00")
    over = part[part > 8 * noise]
    print("cusum: limit %.2f first over %s; before the rise max %.2f" % (8 * noise, over.index[0], part[:start].max()))
    r = residual[start:]
    print("residual first over 3 sd: %s; first two in a row: %s" % (
        r[r > 3 * noise].index[0], r[(r > 3 * noise) & (r.shift(1) > 3 * noise)].index[0]))


def worked_numbers():
    for k in (2, 3, 4):
        p = 2 * norm.sf(k)
        print("beyond %d sd: %.4f %%, per week of 672: %.2f" % (k, 100 * p, 672 * p))
    x = np.array([50, 51, 49, 50, 90.0])
    mad = np.median(np.abs(x - np.median(x)))
    print("outlier: mean %.1f sd %.2f z %.2f; median %.0f mad %.0f robust z %.1f" % (
        x.mean(), x.std(ddof=1), (90 - x.mean()) / x.std(ddof=1), np.median(x), mad, 40 / (1.4826 * mad)))


if __name__ == "__main__":
    faults = make_faults()
    faults.to_csv(FAULTS_CSV)
    worked_numbers()
    result, z, roll, residual, noise = flags(faults)
    report(faults, result)
    fig_two_weeks(faults)
    fig_kinds()
    fig_zscore(faults, z, residual, noise)
    fig_rolling(faults, roll)
    fig_residual(faults, residual, noise)
    fig_cusum(residual, noise)
