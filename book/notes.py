"""Explanations that authors write for a line of code.

Created in December 2026 for the book generator. They are comments directly above
the line, so the code still runs as it is:

    #: One decision per item, **1** if we pack it.
    xs = [model.new_bool_var(f"x_{i}") for i in range(n)]

The website shows an (i) at the end of the line that opens the text. If the line
defines a variable, the text also describes it wherever it is used, see `hovers`.
The text is inline Markdown, including formulas and links to other sections, and
can go on over several `#:` lines.

All other outputs use `strip_notes`, and so does, with a copy of its own,
`.scripts/build.py`.
"""

import re
from dataclasses import dataclass


class NoteError(ValueError):
    """A note has no text or no code to explain."""


@dataclass(frozen=True)
class Note:
    line: int  # in the code without notes, from 0
    text: str  # inline Markdown


def strip_notes(text: str) -> str:
    """Remove all lines with notes, from code or from a whole chapter."""
    return re.sub(r"(?m)^[ \t]*#:.*\n?", "", text)


def split_notes(code: str) -> tuple[str, list[Note]]:
    """The code without its notes, and the notes in the order of the code."""
    clean: list[str] = []
    notes: list[Note] = []
    waiting: list[str] = []
    for line in code.splitlines(keepends=True):
        if line.lstrip().startswith("#:"):
            waiting.append(line.strip().removeprefix("#:").strip())
            continue
        if waiting:
            text = " ".join(waiting).strip()
            if not text or not line.strip():
                raise NoteError(f"a note needs text and code below it: {text!r}")
            notes.append(Note(len(clean), text))
            waiting = []
        clean.append(line)
    if waiting:
        raise NoteError(f"no code below the note {waiting[0]!r}")
    return "".join(clean), notes
