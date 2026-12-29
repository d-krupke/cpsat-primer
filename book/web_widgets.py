"""Puts the widgets of the website and the solver they use in place.

Created in December 2026. A widget is a folder `widgets/<name>/` whose
`widget.js` exports `mount(element)`. `widgets/cpsat/` is not a widget: it runs
CP-SAT for all of them and gets the solver built by `wasm/build.sh`. Neither is
`widgets/instances/`: it reads the data that readers bring. Widgets may use both,
but these must not know any widget; the tests check that.

In `<!-- widget: name/argument -->`, the argument chooses the example. It stands
for the file `widgets/<name>/code/<argument>.js`.
"""

import shutil
from collections.abc import Iterable
from pathlib import Path

SHARED = ("cpsat", "instances")


def copy_widgets(
    names: Iterable[str], source: Path, solver: Path, target: Path
) -> list[str]:
    """Copy the named widgets and what they share to `target`; return what is missing."""
    used = set(names)
    if not used:
        return []
    problems = [
        f"no widgets/{name}/code/{argument}.js"
        for name, slash, argument in (entry.partition("/") for entry in sorted(used))
        if slash and not (source / name / "code" / f"{argument}.js").is_file()
    ]
    for name in sorted({entry.partition("/")[0] for entry in used}):
        if (source / name / "widget.js").is_file():
            _copy(source / name, target / name)
        else:
            problems.append(f"no widgets/{name}/widget.js")
    for name in SHARED:
        _copy(source / name, target / name)
    if (solver / "ortools.js").is_file():
        _copy(solver, target / "cpsat")
    else:
        problems.append("widgets cannot solve: run wasm/build.sh to get wasm/prebuilt")
    return problems


def _copy(source: Path, target: Path) -> None:
    ignore = shutil.ignore_patterns("*.test.mjs", "testing.mjs", "preview*")
    shutil.copytree(source, target, ignore=ignore, dirs_exist_ok=True)
