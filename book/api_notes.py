"""Finds the names of CP-SAT in code and explains them with `api_notes.toml`.

Created in December 2026 for the book generator, so that authors do not have to
explain `new_bool_var` in every snippet. What stands before the dot decides, e.g.
`self.model.add` belongs to `CpModel`. This also works for fragments in which the
type checker does not know what `model` is.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pygments.lexers.python import PythonLexer
from pygments.token import Name


@dataclass(frozen=True)
class Owner:
    before: str  # pattern of what stands before the name in the code
    example: str  # code that has all the names, to look up their signatures


# Sections of `api_notes.toml`; `types` is the only other one
OWNERS = {
    "cp_model": Owner(r"\bcp_model\.", "cp_model"),
    "CpModel": Owner(r"(?<!cp_)model\.", "cp_model.CpModel()"),
    "CpSolver": Owner(r"solver\.", "cp_model.CpSolver()"),
    "SatParameters": Owner(r"\bparameters\.", "cp_model.CpSolver().parameters"),
    "Constraint": Owner(r"\.", "cp_model.CpModel().add(True)"),
}

ApiNotes = dict[str, dict[str, str]]  # section -> name -> explanation


def load_api_notes(
    path: Path = Path(__file__).with_name("api_notes.toml"),
) -> ApiNotes:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def find_api_names(code: str, api: ApiNotes) -> dict[int, tuple[str, str]]:
    """Position of each name in the code -> its section and the name."""
    tokens = PythonLexer(stripnl=False).get_tokens_unprocessed(code)
    names = {start for start, kind, _ in tokens if kind in Name}
    found: dict[int, tuple[str, str]] = {}
    for section, owner in OWNERS.items():
        for match in re.finditer(rf"{owner.before}(\w+)", code):
            if match[1] in api.get(section, {}) and match.start(1) in names:
                found.setdefault(match.start(1), (section, match[1]))
    return dict(sorted(found.items()))
