"""
DSCoEP, time series and sensor data: the data, figures and worked numbers behind
LaTeX/timeseries_{sensors,sampling,timeindex,components,robot_case_study}.tex.

Everything is simulated here with a fixed seed, except the Melbourne temperatures, which are read from
Code/ml/data/daily-minimum-temperatures-in-me.csv (real daily minimum temperatures, 1981 to 1990).

  data/robot_motor_temperature.csv   one simulated week of motor temperature, one reading every 5 minutes
  out/dscoep_ts_*.png                the figures (the slides use copies in LaTeX/images/)

Run: conda activate genai && python sensor_data_intro.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "out")
MELBOURNE = os.path.join(HERE, "..", "..", "ml", "data", "daily-minimum-temperatures-in-me.csv")
ROBOT_CSV = os.path.join(DATA_DIR, "robot_motor_temperature.csv")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Black, greys, line styles and markers only: every figure must read on a black-and-white printer.
GREY = "0.55"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "lines.linewidth": 1.2, "legend.frameon": False,
                     "savefig.dpi": 200})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "dscoep_ts_" + name + ".png"))
    plt.close(fig)


# ---- The robot week -----------------------------------------------------------
def make_robot_week(seed=7):
    """Motor temperature = level + trend + daily pattern + noise, minus a 50-minute logging gap."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2027-01-04", periods=7 * 288, freq="5min", name="time")   # Monday 00:00
    days = np.arange(len(index)) / 288
    trend = 40 + 0.5 * days                                         # half a degree a day
    season = 6 * np.cos(2 * np.pi * (days - 15 / 24))               # warmest at 15:00
    noise = rng.normal(0, 0.8, len(index))
    parts = pd.DataFrame({"trend": trend, "season": season, "noise": noise}, index=index)
    temp = parts.sum(axis=1).round(1).rename("motor_temp")
    keep = ~((index >= "2027-01-06 10:00") & (index < "2027-01-06 10:50"))      # 10 readings lost
    return parts, temp[keep]


def fig_order():
    d = np.array([100.0, 98.1, 95.9, 94.2, 91.8, 90.1])
    t = np.arange(6) / 10
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True)
    ax[0].plot(t, d, "ko-")
    ax[0].set(title="In time order: the robot approaches a wall", xlabel="time (s)", ylabel="distance (cm)")
    ax[1].plot(range(1, 7), d[[3, 0, 5, 2, 4, 1]], "ko-")
    ax[1].set(title="Same six numbers, shuffled", xlabel="position in the list")
    save(fig, "order")
    print("order: mean %.2f  speed %.1f cm/s" % (d.mean(), (d[-1] - d[0]) / 0.5))


def fig_faults():
    rng = np.random.default_rng(3)
    t = np.arange(100)
    base = rng.normal(0, 0.25, 100)
    cases = {"Noise": 25 + 3 * base, "Bias": 27 + base, "Drift": 25 + 0.03 * t + base, "Spike": 25 + base,
             "Stuck": 25 + base, "Dropout": 25 + base}
    cases["Spike"][[30, 71]] += [5, -4]
    cases["Stuck"] = cases["Stuck"] + 1.2 * np.sin(t / 8)
    truth_stuck = 25 + 1.2 * np.sin(t / 8)
    cases["Stuck"][55:] = cases["Stuck"][55]
    cases["Dropout"][40:62] = np.nan
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.3), sharex=True, sharey=True)
    for ax, (name, y) in zip(axes.flat, cases.items()):
        ax.plot(t, truth_stuck if name == "Stuck" else np.full(100, 25.0), "--", color=GREY, label="true value")
        ax.plot(t, y, "k-", lw=0.9, label="sensor reading")
        ax.set_title(name)
    for ax in axes[1]:
        ax.set_xlabel("sample")
    for ax in axes[:, 0]:
        ax.set_ylabel("deg C")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT_DIR, "dscoep_ts_faults.png"))
    plt.close(fig)


def fig_rates():
    fine = np.linspace(0, 2, 2001)

    def signal(t):
        return np.sin(2 * np.pi * t) + 0.4 * np.sin(2 * np.pi * 3 * t)

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.3), sharey=True)
    for ax, fs in zip(axes, (40, 10, 2)):
        t = np.arange(0, 2 + 1e-9, 1 / fs)
        ax.plot(fine, signal(fine), "-", color="0.7", lw=2)
        ax.plot(t, signal(t), "ko--", ms=3, lw=0.8)
        ax.set(title="%d samples per second" % fs, xlabel="time (s)")
    axes[0].set_ylabel("signal")
    save(fig, "rates")
    print("rates: largest sample at 2 Hz: %.6f" % np.abs(signal(np.arange(0, 2.1, 0.5))).max())


def fig_alias():
    fine = np.linspace(0, 1, 2001)
    t = np.arange(11) / 10
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(fine, np.sin(2 * np.pi * 9 * fine), "-", color="0.7", lw=1.2, label="real vibration, 9 Hz")
    ax.plot(fine, -np.sin(2 * np.pi * fine), "k--", lw=1.2, label="what the samples suggest, 1 Hz")
    ax.plot(t, np.sin(2 * np.pi * 9 * t), "ko", ms=5, label="samples, 10 per second")
    ax.set(xlabel="time (s)", ylabel="vibration", ylim=(-1.15, 1.15))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, fontsize=7.5)
    save(fig, "alias")
    assert np.allclose(np.sin(2 * np.pi * 9 * t), -np.sin(2 * np.pi * t))
    for f in (3, 7, 9, 10, 12):
        print("alias: %d Hz sampled at 10 Hz looks like %g Hz" % (f, abs(f - round(f / 10) * 10)))


def fig_gap(temp):
    part = temp["2027-01-06 08:00":"2027-01-06 13:00"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    axes[0].plot(part.index, part, "k-", lw=0.9)
    axes[0].set_title("Line only: the gap is hidden")
    axes[1].plot(part.index, part, "k.", ms=3)
    axes[1].axvspan(pd.Timestamp("2027-01-06 09:55"), pd.Timestamp("2027-01-06 10:50"), fc="0.88", hatch="//", ec="0.6")
    axes[1].text(pd.Timestamp("2027-01-06 10:22"), part.min(), "no data", ha="center", fontsize=8,
                 bbox={"fc": "white", "ec": "none", "pad": 1})
    axes[1].set_title("One dot per reading: the gap shows")
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.HourLocator())
        ax.set_xlabel("6 January 2027")
    axes[0].set_ylabel("motor temp (deg C)")
    save(fig, "gap")


def fig_axis():
    """The same irregular log against row number and against time."""
    minutes = np.array([0, 1, 2, 3, 4, 34, 35, 36, 37, 38])
    volts = 24.0 - 0.02 * minutes
    times = pd.Timestamp("2027-01-04 09:00") + pd.to_timedelta(minutes, unit="min")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), sharey=True)
    axes[0].plot(range(10), volts, "ko-")
    axes[0].set(title="Against row number: a sudden drop?", xlabel="row", ylabel="battery (V)")
    axes[1].plot(times, volts, "ko")
    axes[1].plot(times, volts, "--", color=GREY)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].xaxis.set_major_locator(mdates.MinuteLocator(byminute=(0, 10, 20, 30, 40)))
    axes[1].set(title="Against time: a steady fall and a gap", xlabel="time")
    save(fig, "axis")
    print("axis: volts", volts.round(2))


def fig_stacked():
    rng = np.random.default_rng(11)
    t = pd.date_range("2027-01-04 09:00", periods=120, freq="1s")
    moving = ((np.arange(120) > 20) & (np.arange(120) < 80)).astype(float)
    speed = 0.5 * moving + rng.normal(0, 0.015, 120)
    current = 0.3 + 1.6 * moving + 1.4 * (np.arange(120) == 21) + rng.normal(0, 0.06, 120)
    fig, axes = plt.subplots(2, 1, figsize=(6.2, 2.9), sharex=True)
    axes[0].plot(t, speed, "k-")
    axes[0].set_ylabel("speed (m/s)")
    axes[1].plot(t, current, "k-")
    axes[1].set_ylabel("current (A)")
    axes[1].annotate("starting surge", (t[21], current[21]), (t[34], 2.9), fontsize=8,
                     arrowprops={"arrowstyle": "->"}, va="center")
    axes[1].xaxis.set_major_locator(mdates.SecondLocator(bysecond=(0, 30)))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    axes[1].set_xlabel("4 January 2027")
    save(fig, "stacked")


def fig_components(parts):
    total = parts.sum(axis=1)
    fig, axes = plt.subplots(4, 1, figsize=(6.2, 3.7), sharex=True)
    for ax, (name, y) in zip(axes, [("reading", total), ("trend", parts.trend), ("season", parts.season),
                                    ("noise", parts.noise)]):
        ax.plot(y.index, y, "k-", lw=0.8)
        ax.set_ylabel(name)
    axes[2].axhline(0, color=GREY, lw=0.6)
    axes[3].axhline(0, color=GREY, lw=0.6)
    axes[1].set_ylim(37, 47)
    axes[3].set_ylim(-5, 5)
    axes[3].xaxis.set_major_locator(mdates.DayLocator())
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    fig.align_ylabels()
    save(fig, "components")


def fig_add_mult():
    t = np.arange(0, 6, 0.02)
    level = 10 + 5 * t
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3), sharey=True)
    axes[0].plot(t, level + 4 * np.sin(2 * np.pi * t), "k-")
    axes[0].set(title="Additive: same swing every day", xlabel="day", ylabel="value")
    axes[1].plot(t, level * (1 + 0.3 * np.sin(2 * np.pi * t)), "k-")
    axes[1].set(title="Multiplicative: swing grows with level", xlabel="day")
    for ax in axes:
        ax.plot(t, level, "--", color=GREY)
    save(fig, "addmult")


def fig_trap(temp):
    morning = temp["2027-01-05 06:00":"2027-01-05 14:00"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    axes[0].plot(morning.index, morning, "k-", lw=0.9)
    axes[0].set(title="Eight hours: a strong rise", ylabel="motor temp (deg C)")
    axes[0].xaxis.set_major_locator(mdates.HourLocator(byhour=(6, 8, 10, 12, 14)))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].plot(temp.index, temp, "k-", lw=0.6)
    axes[1].axvspan(morning.index[0], morning.index[-1], fc="0.8", ec="k", ls="--", lw=0.8)
    axes[1].set_title("The whole week: a daily cycle")
    axes[1].xaxis.set_major_locator(mdates.DayLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    save(fig, "trap")
    hours = (morning.index - morning.index[0]).total_seconds() / 3600
    print("trap: slope over the morning %.2f deg C per hour" % np.polyfit(hours, morning, 1)[0])


def fig_melbourne():
    df = pd.read_csv(MELBOURNE, parse_dates=["Date"], index_col="Date")
    s = df["Temperature"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
    axes[0].plot(s.index, s, "k-", lw=0.35)
    axes[0].set(title="Ten years, one reading a day", ylabel="minimum temp (deg C)")
    axes[0].xaxis.set_major_locator(mdates.YearLocator(3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    monthly = s.groupby(s.index.month).mean()
    axes[1].plot(monthly.index, monthly, "ko-", ms=4)
    axes[1].set(title="Average by month", xlabel="month (1 = January)", xticks=(1, 4, 7, 10, 12))
    save(fig, "melbourne")
    print("melbourne:", len(s), "days; warmest month", monthly.idxmax(), round(monthly.max(), 1),
          "coldest", monthly.idxmin(), round(monthly.min(), 1))


def fig_robot(temp):
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(temp.index, temp, "k-", lw=0.6)
    ax.set(xlabel="January 2027", ylabel="motor temp (deg C)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
    save(fig, "robot_week")

    by_hour = temp.groupby(temp.index.hour).mean()
    by_day = temp.groupby(temp.index.date).mean()
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5))
    axes[0].plot(by_hour.index, by_hour, "ko-", ms=3)
    axes[0].set(title="Average by hour of the day", xlabel="hour", ylabel="motor temp (deg C)",
                xticks=range(0, 24, 3))
    axes[1].plot(range(7), by_day.values, "ks-", ms=4)
    axes[1].set(title="Average by day", xticks=range(7), ylim=(39, 45))
    axes[1].set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    save(fig, "robot_profiles")
    print("robot: rows", len(temp), "min", temp.min(), "max", temp.max())
    print("robot: hour means max %.1f at %d, min %.1f at %d" % (by_hour.max(), by_hour.idxmax(),
                                                              by_hour.min(), by_hour.idxmin()))
    print("robot: day means", by_day.round(1).tolist())
    print("robot: slope of day means %.2f deg C per day" % np.polyfit(range(7), by_day.values.astype(float), 1)[0])


def worked_numbers():
    step = 5 / 1024
    code = int(0.365 / step)
    print("adc: step %.2f mV, code %d, back to %.1f mV" % (1000 * step, code, 1000 * code * step))
    a, b = np.array([24.8, 25.3, 24.9, 25.1, 24.9]), np.array([26.9, 27.1, 27.0, 27.0, 27.0])
    print("sensor A mean %.1f range %.1f; sensor B mean %.1f range %.1f" % (a.mean(), np.ptp(a), b.mean(), np.ptp(b)))
    print("IMU: %d bytes an hour, %.1f MB a day" % (100 * 6 * 4 * 3600, 100 * 6 * 4 * 86400 / 1e6))
    print("clock: 20 ppm is %.2f s a day" % (20e-6 * 86400))
    trend = np.arange(40, 48)
    season = np.tile([3, 0, -3, 0], 2)
    noise = np.array([0.2, -0.1, 0.1, -0.2, 0.1, 0.2, -0.1, -0.2])
    y = trend + season + noise
    print("components: y", y.round(1), "cycle means", y[:4].mean().round(3), y[4:].mean().round(3))


if __name__ == "__main__":
    parts, temp = make_robot_week()
    temp.to_csv(ROBOT_CSV)
    worked_numbers()
    fig_order()
    fig_faults()
    fig_rates()
    fig_alias()
    fig_axis()
    fig_gap(temp)
    fig_stacked()
    fig_components(parts)
    fig_add_mult()
    fig_trap(temp)
    fig_melbourne()
    fig_robot(temp)
