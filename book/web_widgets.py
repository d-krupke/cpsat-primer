"""Puts the widgets of the website and the solver they use in place.

Created in December 2026. A widget is a folder `widgets/<name>/` whose
`widget.js` exports `mount(element)`. `widgets/cpsat/` is not a widget: it runs
CP-SAT for all of them and gets the solver built by `wasm/build.sh`. Widgets may
use it, but it must not know any of them; the tests check that.
"""

import shutil
from collections.abc import Iterable
from pathlib import Path


def copy_widgets(
    names: Iterable[str], source: Path, solver: Path, target: Path
) -> list[str]:
    """Copy the named widgets and CP-SAT to `target`; return what is missing."""
    names = set(names)
    if not names:
        return []
    problems = []
    for name in sorted(names):
        if (source / name / "widget.js").is_file():
            _copy(source / name, target / name)
        else:
            problems.append(f"no widgets/{name}/widget.js")
    _copy(source / "cpsat", target / "cpsat")
    if (solver / "cpsat.mjs").is_file():
        _copy(solver, target / "cpsat")
    else:
        problems.append("widgets cannot solve: run wasm/build.sh to get wasm/prebuilt")
    return problems


def _copy(source: Path, target: Path) -> None:
    ignore = shutil.ignore_patterns("*.test.mjs", "testing.mjs")
    shutil.copytree(source, target, ignore=ignore, dirs_exist_ok=True)
