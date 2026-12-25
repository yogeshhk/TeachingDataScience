"""
Runs every Python listing of the DSCoEP time series slides (LaTeX/timeseries_*.tex) and checks that the output
printed on the slide is the output Python gives.

A listing with >>> lines is typed in line by line and its output compared. Any other listing is run as a script.
A comment at the top of a listing may name a ready-made variable (see CONTEXT); only then is it supplied.
Listings that need data which is not in the repo are skipped until the data is there.

Run: conda activate genai && python -m pytest test_slide_listings.py -v
"""
import contextlib
import functools
import io
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
LATEX_DIR = HERE.parents[2] / "LaTeX"
LISTING = re.compile(r"\\begin\{lstlisting\}(?:\[[^\]]*\])?\n(.*?)\\end\{lstlisting\}", re.DOTALL)


def _series(name, column):
    return pd.read_csv(DATA_DIR / name, parse_dates=["time"], index_col="time")[column]


def _expected():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    y = _series("robot_motor_faults.csv", "motor_temp").asfreq("15min")
    fit = ExponentialSmoothing(y.iloc[:672], trend="add", seasonal="add", seasonal_periods=96).fit()
    return fit.fittedvalues, fit.forecast(672)


@functools.lru_cache
def _residuals():
    y = _series("robot_motor_faults.csv", "motor_temp").asfreq("15min")
    fitted, forecast = _expected()
    return y.iloc[:672] - fitted, y.iloc[672:] - forecast


CONTEXT = {
    "temp": lambda: _series("robot_motor_temperature.csv", "motor_temp"),
    "hourly": lambda: _series("robot_motor_temperature.csv", "motor_temp").asfreq("5min").interpolate()
    .resample("1h").mean(),
    "normal": lambda: _series("robot_motor_faults.csv", "motor_temp").asfreq("15min").iloc[:672],
    "watched": lambda: _series("robot_motor_faults.csv", "motor_temp").asfreq("15min").iloc[672:],
    "truth": lambda: _series("robot_motor_faults.csv", "event").iloc[672:].notna(),
    "residual_normal": lambda: _residuals()[0].copy(),
    "residual": lambda: _residuals()[1].copy(),
}


def namespace_for(code):
    head = []
    for line in code.splitlines():
        if not line.startswith("#"):
            break
        head.append(line)
    words = set(re.findall(r"\w+", " ".join(head)))
    return {name: make() for name, make in CONTEXT.items() if name in words}


def run_listing(code, workdir):
    """Return the listing with the real output after every >>> statement; comment lines stay where they are."""
    space, out, old = namespace_for(code), [], os.getcwd()
    lines, i = code.rstrip("\n").split("\n"), 0
    os.chdir(workdir)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ">>>" not in code:
                exec(compile(code, "listing", "exec"), space)
                return code.rstrip("\n")
            while i < len(lines):
                if not lines[i].startswith(">>>"):
                    if lines[i].startswith("#"):
                        out.append(lines[i])
                    i += 1
                    continue
                statement = [lines[i]]
                i += 1
                while i < len(lines) and lines[i].startswith("..."):
                    statement.append(lines[i])
                    i += 1
                source = "\n".join(s[4:] for s in statement) + "\n"
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    exec(compile(source, "listing", "single" if source.count("\n") == 1 else "exec"), space)
                out += statement + [s.rstrip() for s in printed.getvalue().rstrip("\n").split("\n") if s.strip()]
    finally:
        os.chdir(old)
    return "\n".join(out)


def listings():
    for path in sorted(LATEX_DIR.glob("timeseries_*.tex")):
        for number, code in enumerate(LISTING.findall(path.read_text(encoding="utf-8")), 1):
            yield pytest.param(code, id=f"{path.stem}-{number}")


@pytest.mark.parametrize("code", listings())
def test_listing(code, tmp_path):
    needed = re.findall(r"read_csv\('([\w.]+)'", code)
    for name in needed:
        if not (DATA_DIR / name).is_file():
            pytest.skip(f"{name} is not here; see the script that makes it")
        (tmp_path / name).write_bytes((DATA_DIR / name).read_bytes())
    shown = [line.rstrip() for line in code.rstrip("\n").split("\n") if line.strip()]
    assert [line for line in run_listing(code, tmp_path).split("\n") if line.strip()] == shown
