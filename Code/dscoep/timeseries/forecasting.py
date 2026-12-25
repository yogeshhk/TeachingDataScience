"""
DSCoEP, forecasting a time series: the data, figures and worked numbers behind
LaTeX/timeseries_forecast_{baselines,smoothing,arima,wrapup}.tex.

The robot motor temperature (sensor_data_intro.py) and the gearbox vibration (made here) are simulated. The
Melbourne temperatures are real (Code/ml/data/daily-minimum-temperatures-in-me.csv).

  data/robot_gearbox_vibration.csv   150 days of vibration level, one value a day
  out/dscoep_ts_fc_*.png             the figures (the slides use copies in LaTeX/images/)

Needs statsmodels. Run: conda activate genai && python forecasting.py
"""
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf

from sensor_data_intro import DATA_DIR, GREY, MELBOURNE, make_robot_week, save

VIBRATION_CSV = os.path.join(DATA_DIR, "robot_gearbox_vibration.csv")


def scores(actual, forecast):
    error = np.asarray(actual) - np.asarray(forecast)
    return np.abs(error).mean(), np.sqrt((error ** 2).mean())


def make_vibration(seed=2, n=150):
    """The daily change follows its own past: change = 0.004 + 0.6 * previous change + noise."""
    rng = np.random.default_rng(seed)
    noise, change = rng.normal(0, 0.05, n), np.zeros(n)
    for i in range(1, n):
        change[i] = 0.004 + 0.6 * change[i - 1] + noise[i]
    index = pd.date_range("2027-01-04", periods=n, freq="D", name="time")
    return pd.Series((3 + change.cumsum()).round(3), index=index, name="vibration")


def holt_winters(train, period):
    return ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=period).fit()


def day_axis(ax, fmt="%a"):
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def fig_split(hourly):
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(hourly), 24, replace=False))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.5), sharey=True)
    axes[0].plot(hourly.index, hourly, "-", color="0.65", lw=1)
    axes[0].plot(hourly.index[pick], hourly.iloc[pick], "ko", ms=3.5, label="test hours")
    axes[0].set_title("Shuffled: the answer is next door")
    axes[1].plot(hourly.index[:-24], hourly[:-24], "-", color="0.65", lw=1)
    axes[1].plot(hourly.index[-24:], hourly[-24:], "ko", ms=3, label="test hours")
    axes[1].axvline(hourly.index[-24], color="k", ls="--", lw=0.8)
    axes[1].set_title("By time: the last day is the test")
    axes[0].set_ylabel("motor temp (deg C)")
    for ax in axes:
        day_axis(ax)
        ax.set_ylim(29, 51)
        ax.legend(fontsize=8, loc="lower left")
    save(fig, "fc_split")


def robot_forecasts(train, h=24):
    drift = (train.iloc[-24:].mean() - train.iloc[:24].mean()) / (len(train) / 24 - 1)
    return {"mean of all": np.full(h, train.mean()), "naive": np.full(h, train.iloc[-1]),
            "seasonal naive": train.values[-24:], "seasonal naive + drift": train.values[-24:] + drift,
            "Holt, no season": ExponentialSmoothing(train, trend="add").fit().forecast(h).values,
            "Holt-Winters": holt_winters(train, 24).forecast(h).values}


def fig_robot(hourly):
    train, test = hourly[:-24], hourly[-24:]
    f = robot_forecasts(train)
    for name, y in f.items():
        print("robot, Sunday, %-23s MAE %.2f RMSE %.2f" % ((name,) + scores(test, y)))
    past = train[-24:]
    for out, names in [("fc_baselines", ["mean of all", "naive", "seasonal naive"]),
                       ("fc_holtwinters", ["seasonal naive", "Holt-Winters"])]:
        fig, ax = plt.subplots(figsize=(6.2, 2.6))
        ax.plot(past.index, past, "-", color="0.55", lw=1.4, label="Saturday (known)")
        ax.plot(test.index, test, "o", color="0.55", ms=3.5, label="Sunday (actual)")
        for name, style in zip(names, ["k:", "k--", "k-"] if len(names) == 3 else ["k--", "k-"]):
            ax.plot(test.index, f[name], style, lw=1.4, label=name)
        ax.set_ylabel("motor temp (deg C)")
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 6, 12, 18)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\n%H:%M"))
        ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        save(fig, out)


def rolling_origin(hourly):
    """Forecast Thursday, Friday, Saturday and Sunday in turn, each from the days before it."""
    names, rows = ["naive", "seasonal naive", "seasonal naive + drift", "Holt-Winters"], []
    for day in range(3, 7):
        train, test = hourly.iloc[:24 * day], hourly.iloc[24 * day:24 * (day + 1)]
        f = robot_forecasts(train)
        rows.append([scores(test, f[n])[0] for n in names])
    table = pd.DataFrame(rows, index=["Thu", "Fri", "Sat", "Sun"], columns=names)
    table.loc["mean"] = table.mean()
    print("rolling origin, MAE\n", table.round(2).to_string())
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    for row, day in enumerate(range(3, 7)):
        ax.barh(-row, day, color="0.8", ec="k", lw=0.8, height=0.55)
        ax.barh(-row, 1, left=day, color="white", ec="k", hatch="///", lw=0.8, height=0.55)
    ax.set(xticks=np.arange(7) + 0.5, yticks=[0, -1, -2, -3])
    ax.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_yticklabels(["round 1", "round 2", "round 3", "round 4"])
    ax.legend(ax.patches[:2], ["learn from", "forecast and score"], fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fc_rolling")


def fig_melbourne():
    s = pd.read_csv(MELBOURNE, parse_dates=["Date"], index_col="Date")["Temperature"].resample("MS").mean()
    train, test = s[:-12], s[-12:]
    f = {"naive": np.full(12, train.iloc[-1]), "seasonal naive": train.values[-12:],
         "mean of the same month": train.groupby(train.index.month).mean().values,
         "Holt-Winters": holt_winters(train, 12).forecast(12).values}
    for name, y in f.items():
        print("melbourne 1990, %-23s MAE %.2f RMSE %.2f" % ((name,) + scores(test, y)))
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(range(1, 13), test, "o", color="0.55", ms=5, label="1990 (actual)")
    for name, style in [("seasonal naive", "k:"), ("mean of the same month", "k--"), ("Holt-Winters", "k-")]:
        ax.plot(range(1, 13), f[name], style, lw=1.4, label=name)
    ax.set(xlabel="month of 1990", ylabel="mean minimum temp (deg C)", xticks=range(1, 13))
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fc_melbourne")


def fig_ar():
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 1, 120)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.2), sharey=True)
    for ax, phi in zip(axes, (0.0, 0.5, 0.95)):
        y = np.zeros(120)
        for i in range(1, 120):
            y[i] = phi * y[i - 1] + noise[i]
        ax.plot(y, "k-", lw=0.8)
        ax.axhline(0, color=GREY, lw=0.7, ls="--")
        ax.set(title="phi = %g" % phi, xlabel="time step")
    save(fig, "fc_ar")


def vibration_study(y):
    train, test = y[:-14], y[-14:]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    axes[0].plot(y.index, y, "k-", lw=1)
    axes[0].set(title="vibration level (mm/s)")
    axes[1].plot(y.index, y.diff(), "k-", lw=0.7)
    axes[1].axhline(0, color=GREY, lw=0.7, ls="--")
    axes[1].set(title="change from day to day")
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    save(fig, "fc_vibration")
    print("vibration change: acf", acf(y.diff().dropna(), nlags=5).round(2))

    for order in [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0)]:
        fit = ARIMA(train, order=order, trend="t").fit()
        print("vibration", order, "AIC %.1f" % fit.aic, "MAE %.3f RMSE %.3f" % scores(test, fit.forecast(14)))
    fit = ARIMA(train, order=(1, 1, 0), trend="t").fit()
    print(fit.params.round(3).to_string())
    print("vibration naive MAE %.3f RMSE %.3f" % scores(test, np.full(14, train.iloc[-1])))
    early, late = y[:-50], y[-50:]                        # one day ahead, 50 times
    one = ARIMA(early, order=(1, 1, 0), trend="t").fit().append(late).predict(late.index[0], late.index[-1])
    step = (early.iloc[-1] - early.iloc[0]) / (len(early) - 1)
    print("vibration one day ahead, 50 days: naive MAE %.3f, drift MAE %.3f, ARIMA MAE %.3f"
          % (scores(late, y.shift(1)[-50:])[0], scores(late, y.shift(1)[-50:] + step)[0], scores(late, one)[0]))
    forecast = fit.get_forecast(14)
    band = forecast.conf_int(alpha=0.05)
    print("vibration band width: day 1 %.2f, day 14 %.2f" % tuple((band.iloc[:, 1] - band.iloc[:, 0]).iloc[[0, -1]]))
    print("inside the band:", ((test >= band.iloc[:, 0]) & (test <= band.iloc[:, 1])).sum(), "of 14")

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(train.index[-40:], train[-40:], "k-", lw=1, label="known")
    ax.plot(test.index, test, "ko", ms=3.5, label="actual")
    ax.plot(test.index, forecast.predicted_mean, "k--", lw=1.4, label="ARIMA(1,1,0)")
    ax.fill_between(test.index, band.iloc[:, 0], band.iloc[:, 1], fc="0.88", ec="0.5", lw=0.6, label="95% range")
    ax.plot(test.index, np.full(14, train.iloc[-1]), "k:", lw=1.2, label="naive")
    ax.set_ylabel("vibration (mm/s)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "fc_arima")


def seasonal_arima(hourly):
    train, test = hourly[:-24], hourly[-24:]
    fit = ARIMA(train, order=(1, 0, 0), seasonal_order=(0, 1, 0, 24), trend="t").fit()
    print("robot, seasonal ARIMA (1,0,0)(0,1,0,24) MAE %.2f RMSE %.2f" % scores(test, fit.forecast(24)))


if __name__ == "__main__":
    temp = make_robot_week()[1]
    hourly = temp.asfreq("5min").interpolate().resample("1h").mean()
    vibration = make_vibration()
    vibration.to_csv(VIBRATION_CSV)
    fig_split(hourly)
    fig_robot(hourly)
    rolling_origin(hourly)
    seasonal_arima(hourly)
    fig_melbourne()
    fig_ar()
    vibration_study(vibration)
