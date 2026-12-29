"""Tests for the interactive examples of the website, created in December 2026."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from book.config import ROOT
from book.web_widgets import SHARED, copy_widgets


def _write(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_text(name, encoding="utf-8")
    return folder


def test_widgets_are_copied_with_the_solver(tmp_path: Path):
    """The page loads both from the site itself; tests are of no use there."""
    _write(tmp_path / "widgets/w", "widget.js", "w.test.mjs")
    _write(tmp_path / "widgets/cpsat", "client.js", "testing.mjs")
    _write(tmp_path / "widgets/instances", "field.js")
    solver = _write(tmp_path / "wasm", "ortools.js", "LICENSES.txt")
    target = tmp_path / "site"
    assert copy_widgets(["w"], tmp_path / "widgets", solver, target) == []
    copied = {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()}
    expected = {"w/widget.js", "cpsat/client.js", "cpsat/ortools.js"}
    expected |= {"instances/field.js"}
    assert copied == expected | {"cpsat/LICENSES.txt"}


def test_missing_parts_are_problems(tmp_path: Path):
    """Otherwise only readers would notice that a widget does not work."""
    _write(tmp_path / "widgets/cpsat", "client.js")
    _write(tmp_path / "widgets/instances", "field.js")
    target = tmp_path / "site"
    found = copy_widgets(["w"], tmp_path / "widgets", tmp_path / "no", target)
    assert "widgets/w/widget.js" in found[0]
    assert "wasm/build.sh" in found[1]


def test_argument_chooses_a_file(tmp_path: Path):
    """One widget runs many examples; a name without code is found when building."""
    code = _write(tmp_path / "widgets/w/code", "a.js")
    _write(tmp_path / "widgets/cpsat", "client.js")
    _write(tmp_path / "widgets/instances", "field.js")
    (code.parent / "widget.js").write_text("w", encoding="utf-8")
    solver = _write(tmp_path / "wasm", "ortools.js")
    target = tmp_path / "site"
    names = ["w/a", "w/b"]
    found = copy_widgets(names, tmp_path / "widgets", solver, target)
    assert found == ["no widgets/w/code/b.js"]
    assert (target / "w/code/a.js").is_file()


def test_nothing_is_copied_without_widgets(tmp_path: Path):
    """Books without widgets do not need the solver, so nothing is missing."""
    target = tmp_path / "site"
    assert copy_widgets([], tmp_path, tmp_path, target) == []
    assert not target.exists()


def test_shared_code_knows_no_widget():
    """Otherwise, no widget could be changed or removed on its own."""
    widgets = [path for path in (ROOT / "widgets").iterdir() if path.is_dir()]
    names = {path.name for path in widgets}
    for widget in widgets:
        text = "".join(path.read_text("utf-8") for path in widget.glob("*.*js"))
        used = set(re.findall(r"[\"']\.\./([\w-]+)/", text))
        allowed = {"cpsat"} if widget.name in SHARED else set(SHARED)
        assert used & names <= allowed, widget.name


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_javascript():
    """The widgets' own tests, including CP-SAT itself where it is built."""
    files = [str(path) for path in (ROOT / "widgets").rglob("*.test.mjs")]
    assert files
    done = subprocess.run(["node", "--test", *files], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_editable_code_names_the_package():
    """Readers see where "cpsat" comes from, since it is no package on npm."""
    widgets = ROOT / "widgets"
    code = [*widgets.glob("*/code/*.js"), widgets / "lns/move.js"]
    for file in [*code, widgets / "knapsack/code.js"]:
        before = file.read_text("utf-8").partition("import { Cp")[0]
        assert before.endswith("/or-tools-wasm\n"), file
