"""
Runs the Python listings of the rebuilt DSCoEP Python and NLP slides and checks that the output printed on the slide is
the output Python gives. (The time series slides have their own test in timeseries/.)

A topic file in LaTeX/ is tested once it contains this line, which its owner adds when rebuilding it:
  % listings: tested

Inside a tested file:
  - A listing with >>> lines is typed in line by line and its output compared. An error that the slide wants to show is
    written as its last line only (ValueError: ...). Any other listing is run as a script.
  - Every listing runs alone, imports included. If it needs something ready-made, put the code for it in TeX comments
    directly above the listing, and name each ready-made variable in a # comment at the top of the listing:
        %setup: import pandas as pd
        %setup: df = pd.read_csv('titanic.csv')
        \\begin{lstlisting}
        # pd and df (the Titanic passengers) are ready
        >>> df.shape
  - %varies        above a listing: run it, but do not compare the output (timings)
  - %norun: why    above a listing: do not run it
  - At most 14 lines, no "import *", no basicstyle option.
  - Listings in another language ([language=bash]) are left alone. Data files come from slide_data.py.

Run: conda activate genai && python -m pytest test_slide_listings.py -v
One topic file: add -k python_intro_numpy. Run the files that use spaCy on their own: loaded after other libraries in the
same process, it can fail on Windows with a DLL error.
"""
import contextlib
import io
import os
import re
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import slide_data

LATEX_DIR = HERE.parents[1] / "LaTeX"
MARK = re.compile(r"^% listings: tested\s*$", re.MULTILINE)
LISTING = re.compile(
    r"((?:^[ \t]*%(?:setup:|varies|norun:)[^\n]*\n)*)"
    r"^[ \t]*\\begin\{lstlisting\}(?:\[([^\]]*)\])?[ \t]*\n(.*?)^[ \t]*\\end\{lstlisting\}",
    re.DOTALL | re.MULTILINE)
MAX_LINES = 14


def parse(text):
    """Yield (setup code, flags, options, listing) for every live listing of a topic file."""
    for notes, options, code in LISTING.findall(text):
        setup, flags = [], {}
        for note in notes.splitlines():
            kind, _, rest = note.strip()[1:].partition(":")
            if kind == "setup":
                setup.append(rest[1:] if rest.startswith(" ") else rest)
            else:
                flags[kind.strip()] = rest.strip()
        yield "\n".join(setup), flags, options, code


def namespace_for(setup, code):
    """Run the setup. Every variable the listing takes from it must be named in the comment at the listing's top."""
    space = {"__name__": "listing"}
    exec(compile(setup, "setup", "exec"), space)
    head = []
    for line in code.splitlines():
        if not line.startswith("#"):
            break
        head.append(line)
    named = set(re.findall(r"\w+", " ".join(head)))
    body = "\n".join(code.splitlines()[len(head):])
    used = {name for name in space if not name.startswith("__") and re.search(rf"\b{name}\b", body)}
    assert used <= named, f"ready-made but not named in the top comment: {sorted(used - named)}"
    return {name: value for name, value in space.items() if name in named or name.startswith("__")}


def run_statement(source, space):
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        try:
            exec(compile(source + "\n", "listing", "single"), space)
        except Exception as error:
            print(f"{type(error).__name__}: {error}")
    return [line.rstrip() for line in printed.getvalue().split("\n") if line.strip()]


def run_listing(code, space):
    """Return the listing's lines with the real output after every >>> statement."""
    lines, out, i = code.rstrip("\n").split("\n"), [], 0
    if ">>>" not in code:
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(code, "listing", "exec"), space)
        return lines
    while i < len(lines):
        if not lines[i].startswith(">>>"):
            if lines[i].startswith("#"):
                out.append(lines[i])
            i += 1
            continue
        statement = [lines[i]]
        i += 1
        while i < len(lines) and (lines[i].startswith("... ") or lines[i] == "..."):
            statement.append(lines[i])
            i += 1
        out += statement + run_statement("\n".join(s[4:] for s in statement) + "\n", space)
    return out


def solid(lines):
    return [line.rstrip() for line in lines if line.strip()]


def listings():
    for path in sorted(LATEX_DIR.glob("*.tex")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if MARK.search(text):
            for number, item in enumerate(parse(text), 1):
                yield pytest.param(*item, id=f"{path.stem}-{number}")


def check(setup, flags, options, code, workdir):
    if "norun" in flags:
        pytest.skip(flags["norun"])
    if "language" in options and "python" not in options.lower():
        pytest.skip("not Python")
    assert "basicstyle" not in options
    assert "import *" not in code
    shown = solid(code.split("\n"))
    assert len(code.rstrip("\n").split("\n")) <= MAX_LINES
    for name in slide_data.FILES:
        if name in setup + code:
            shutil.copy(slide_data.path(name), workdir)
    if "plotly" in setup + code:
        import plotly.io
        plotly.io.show = lambda *args, **kwargs: None      # no browser window
    old = os.getcwd()
    os.chdir(workdir)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            real = solid(run_listing(code, namespace_for(setup, code)))
    finally:
        os.chdir(old)
        import matplotlib.pyplot as plt
        plt.close("all")
    if "varies" not in flags:
        assert real == shown


@pytest.mark.parametrize("setup, flags, options, code", listings())
def test_listing(setup, flags, options, code, tmp_path):
    check(setup, flags, options, code, tmp_path)


# ---- The checker itself ---------------------------------------------------------------------------------------------
GOOD = r"""
%setup: import pandas as pd
%setup: df = pd.read_csv('titanic.csv')
\begin{lstlisting}
# df (the Titanic passengers) is ready
>>> df.shape
(891, 12)
>>> for c in df.columns[:2]:
...     print(c)
PassengerId
Survived
\end{lstlisting}
\begin{lstlisting}
>>> import numpy as np
>>> np.ones((3, 4)) + np.ones(3)
ValueError: operands could not be broadcast together with shapes (3,4) (3,)
\end{lstlisting}
\begin{lstlisting}[language=Python]
import plotly.express as px
fig = px.scatter(px.data.iris(), x='sepal_width', y='sepal_length')
fig.show()
\end{lstlisting}
"""


@pytest.mark.parametrize("item", parse(GOOD))
def test_checker_accepts(item, tmp_path):
    check(*item, tmp_path)


@pytest.mark.parametrize("text", [
    "\\begin{lstlisting}\n>>> 1 + 1\n3\n\\end{lstlisting}",                                       # wrong output
    "%setup: a = 1\n\\begin{lstlisting}\n>>> a\n1\n\\end{lstlisting}",                            # a is not announced
    "\\begin{lstlisting}\nfrom math import *\n\\end{lstlisting}",                                 # import *
])
def test_checker_rejects(text, tmp_path):
    with pytest.raises(AssertionError):
        check(*next(parse(text)), tmp_path)


@pytest.mark.parametrize("name", slide_data.FILES)
def test_dataset_is_here(name):
    assert slide_data.path(name).is_file()
