"""Syntax check for every notebook and script in this folder, without running them.

Notebooks: every code cell must compile once IPython-only lines are removed: line magics
(`%...`), shell escapes (`!...` and `x = !...`), `pip install` automagic, help lines (`obj?`)
and a lone `;`. A cell that starts with a non-Python cell magic (`%%bash`, `%%html`,
`%%writefile` and the like) is skipped. Scripts: every `.py` file must byte-compile.
Known failures are listed in XFAIL with a reason; xfail is strict, so a fixed file shows
up as XPASS and should then leave the list.

Nothing is imported or executed, so the check needs no data, GPU or third-party packages.
Run from the repo's `Code/` folder:

    conda run -n genai python -m pytest <this folder> -q
"""
import ast
import json
import py_compile
import re
import warnings
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SKIP_PARTS = {".ipynb_checkpoints", "__pycache__"}

# Cell magics whose body is still Python.
PYTHON_CELL_MAGICS = {"time", "timeit", "capture", "prun", "debug"}

# Third-party files kept unedited that are known not to compile under Python 3.
# Key: path relative to this folder (forward slashes). Value: reason.
PY2 = "Python 2 source (print statement); kept as published"
HTML = "saved GitHub HTML page, not a notebook; re-download the raw .ipynb from upstream"
XFAIL = {
    "data/titanic/gendermodel.py": PY2 + " (Kaggle Titanic starter script)",
    "data/titanic/myfirstforest.py": PY2 + " (Kaggle Titanic starter script)",
    "ml_spam_filter_radimrehurek.ipynb": PY2,
    "ml_decisiontree_bikeshare_exercise.ipynb": HTML + " (justmarkham/DAT8)",
    "ml_Hotel Optimize Click-throug_SusanLi.ipynb": "a cell has stray indentation in the original",
    "ml_Hotel recommendatio_SusanLi.ipynb": "a half-commented dict literal leaves stray indentation",
    "ml_Time Series of Price Anomaly Detection Expedi_SusanLi.ipynb":
        "an `if (` condition is cut off in the original cell",
}

MAGIC_LINE = re.compile(r"^\s*%%?[A-Za-z]"             # %matplotlib, %time ...
                        r"|^\s*%\s+(matplotlib|pylab|load_ext|autoreload)\b")  # % matplotlib
SHELL_LINE = re.compile(r"^\s*!(?!=)")                 # !ls (not a `!=` continuation)
SHELL_ASSIGN = re.compile(r"^\s*[\w, ]+=\s*[!%][A-Za-z]")  # files = !ls
AUTOMAGIC = re.compile(r"^\s*(pip|conda) install\b")   # pip install x (IPython automagic)
HELP_LINE = re.compile(r"^\s*[\w.\[\]()'\"]+\?{1,2}\s*$")  # obj? or obj??
LONE_SEMICOLON = re.compile(r"^\s*;\s*$")              # output suppressor on its own line
STRIP = (MAGIC_LINE, SHELL_LINE, SHELL_ASSIGN, AUTOMAGIC, HELP_LINE, LONE_SEMICOLON)
# A bare `%bash` (and the like) on the first line marks a shell or markup cell.
NON_PYTHON_LINE_MAGICS = {"%bash", "%sh", "%html", "%latex", "%javascript", "%js"}


def _files(pattern):
    return sorted(p for p in HERE.rglob(pattern) if not SKIP_PARTS & set(p.parts))


def _params(paths):
    out = []
    for p in paths:
        rel = p.relative_to(HERE).as_posix()
        marks = []
        if rel in XFAIL:
            marks.append(pytest.mark.xfail(strict=True, reason=XFAIL[rel]))
        out.append(pytest.param(p, id=rel, marks=marks))
    return out


def _cells(nb):
    """Cells of an nbformat 4 notebook, or of every worksheet of an nbformat 3 one."""
    if "cells" in nb:
        return nb["cells"]
    return [c for ws in nb.get("worksheets", []) for c in ws.get("cells", [])]


def _cell_source(cell):
    src = cell.get("source", cell.get("input", ""))  # nbformat 3 code cells use "input"
    return "".join(src) if isinstance(src, list) else src


def _strip_ipython(src):
    """Return the cell as plain Python, or None when the cell is not Python."""
    lines = src.splitlines()
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if first.startswith("%%") or first in NON_PYTHON_LINE_MAGICS:
        words = first.lstrip("%").split()
        if not words or words[0] not in PYTHON_CELL_MAGICS:
            return None
    kept = []
    for ln in lines:
        s = ln.lstrip()
        if any(rx.match(ln) for rx in STRIP):
            # blank at top level (keeps `from __future__` first); `pass` inside a block
            indent = ln[: len(ln) - len(s)]
            kept.append(indent + "pass" if indent else "")
        else:
            kept.append(ln)
    return "\n".join(kept)


def _is_python_notebook(nb):
    meta = nb.get("metadata", {})
    lang = (meta.get("language_info", {}).get("name")
            or meta.get("kernelspec", {}).get("language") or "python")
    return lang.lower().startswith("python") or lang.lower() == "ipython"


@pytest.mark.parametrize("path", _params(_files("*.ipynb")))
def test_notebook_cells_compile(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    if not _is_python_notebook(nb):
        pytest.skip("not a Python notebook")
    cells = _cells(nb)
    assert cells, "no cells found"
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        code = _strip_ipython(_cell_source(cell))
        if code is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                compile(code, f"{path.name}[cell {i}]", "exec",
                        flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
            except SyntaxError as exc:
                pytest.fail(f"cell {i}: {exc.msg} (line {exc.lineno})")


@pytest.mark.parametrize("path", _params(_files("*.py")))
def test_script_compiles(path, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        py_compile.compile(str(path), cfile=str(tmp_path / "out.pyc"), doraise=True)
