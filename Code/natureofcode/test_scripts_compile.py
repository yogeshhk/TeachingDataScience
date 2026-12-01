"""Offline check: every script in src/ byte-compiles. Nothing is run (the sketches open py5 windows)."""
import pathlib
import py_compile

import pytest

SCRIPTS = sorted((pathlib.Path(__file__).parent / "src").rglob("*.py"))


def test_scripts_found():
    assert SCRIPTS, "no scripts found under src/"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_script_compiles(path):
    py_compile.compile(str(path), doraise=True)
