"""
Draws the plot of the Pandas slides (LaTeX/python_intro_pandas.tex). The concept diagrams are TikZ, in the slides.

Run: conda run -n genai python figures.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_data
from slide_style import plt, save


def bike_monthly():
    """Mean rentals per hour in each month. The file holds the first 19 days of every month."""
    b = pd.read_csv(slide_data.path("bikeshare.csv"), parse_dates=["datetime"], index_col="datetime")
    monthly = b["count"].resample("MS").mean()
    fig, ax = plt.subplots(figsize=(3.2, 1.36))     # the CheatSheet height limit, so the text is not shrunk
    ax.plot(monthly.index, monthly.values, "-o", color="0.0", markersize=2.5)
    ax.set(ylabel="rentals per hour", ylim=(0, None))
    ax.set_xticks(pd.to_datetime(["2011-01-01", "2011-07-01", "2012-01-01", "2012-07-01"]),
                  ["Jan 2011", "Jul 2011", "Jan 2012", "Jul 2012"])
    save(fig, "pandas_bike_monthly")


if __name__ == "__main__":
    bike_monthly()
