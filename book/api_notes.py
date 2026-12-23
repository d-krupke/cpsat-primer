"""Finds the names of CP-SAT in code and explains them with `api_notes.toml`.

Created in December 2026 for the book generator, so that authors do not have to
explain `new_bool_var` in every snippet. Python has no types to look at here;
what stands before the dot decides, e.g. `self.model.add` belongs to `CpModel`.
"""

import re
import tomllib
from collections.abc import Sequence
from pathlib import Path

from pygments.lexers.python import PythonLexer
from pygments.token import Name

from .notes import Note

# Section of `api_notes.toml` -> what stands before the name in the code
OWNERS = {
    "cp_model": r"\bcp_model\.",
    "CpModel": r"(?<!cp_)model\.",
    "CpSolver": r"solver\.",
    "SatParameters": r"\bparameters\.",
    "Constraint": r"\.",
}

ApiNotes = dict[str, dict[str, str]]  # section -> name -> explanation


def load_api_notes(
    path: Path = Path(__file__).with_name("api_notes.toml"),
) -> ApiNotes:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def add_api_notes(code: str, notes: Sequence[Note], api: ApiNotes) -> list[Note]:
    """All notes in the order of the code.

    Every name is explained once per snippet, and not where the author already
    explains something.
    """
    tokens = PythonLexer(stripnl=False).get_tokens_unprocessed(code)
    names = {start for start, kind, _ in tokens if kind in Name}
    result = list(notes)
    for section, texts in api.items():
        for name, text in texts.items():
            for match in re.finditer(rf"{OWNERS[section]}({name})\b", code):
                note = Note(match.start(1), match.end(1), text)
                if note.start in names and not any(map(note.overlaps, result)):
                    result.append(note)
                    break
    return sorted(result, key=lambda note: note.start)
