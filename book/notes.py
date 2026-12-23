"""Explanations that open when a reader points at a part of the code.

Created in December 2026 for the book generator. Authors write them as comments
directly above the line they explain, so the code still runs as it is:

    #: xs: One decision per item, **1** if we pack it.
    xs = [model.new_bool_var(f"x_{i}") for i in range(n)]

- Up to the first `: ` stands the code to mark; its first appearance in the line
  is taken. Anything that is not there is an error, so notes cannot get stale.
- The rest is inline Markdown, including formulas and links to other sections.
- Long notes continue on lines that are indented: `#:   more text`.
- One line can have several notes, but they must not overlap.

Names of CP-SAT are explained by themselves, see `api_notes`. Only the website
shows notes. All other outputs use `strip_notes`, and so does, with a copy of its
own, `.scripts/build.py`.
"""

import re
from dataclasses import dataclass

_NOTE = re.compile(r"\s*#:(?P<indent>\s*)(?P<text>.*)")


class NoteError(ValueError):
    """A note is malformed or does not fit the code below it."""


@dataclass(frozen=True)
class Note:
    start: int  # position in the code without notes
    end: int
    text: str  # inline Markdown

    def overlaps(self, other: "Note") -> bool:
        return self.start < other.end and other.start < self.end


def strip_notes(text: str) -> str:
    """Remove all lines with notes, from code or from a whole chapter."""
    return re.sub(r"(?m)^[ \t]*#:.*\n?", "", text)


def split_notes(code: str) -> tuple[str, list[Note]]:
    """The code without its notes, and the notes in the order of the code."""
    clean = ""
    notes: list[Note] = []
    waiting: list[str] = []
    for line in code.splitlines(keepends=True):
        if match := _NOTE.fullmatch(line.rstrip("\n")):
            if len(match["indent"]) > 1 and waiting:
                waiting[-1] += f" {match['text']}"
            else:
                waiting.append(match["text"])
            continue
        notes += [_place(text, line, len(clean)) for text in waiting]
        waiting = []
        clean += line
    if waiting:
        raise NoteError(f"no code below the note {waiting[0]!r}")
    notes.sort(key=lambda note: note.start)
    for first, second in zip(notes, notes[1:]):
        if first.overlaps(second):
            raise NoteError(f"overlapping notes {first.text!r} and {second.text!r}")
    return clean, notes


def _place(note: str, line: str, offset: int) -> Note:
    target, separator, text = note.partition(": ")
    if not separator or not target or not text.strip():
        raise NoteError(f"write notes as `#: code: explanation`, not {note!r}")
    # `x` means the variable, not the first letter of `x_max`.
    before = r"(?<!\w)" if re.match(r"\w", target) else ""
    after = r"(?!\w)" if re.search(r"\w$", target) else ""
    found = re.search(before + re.escape(target) + after, line)
    if not found:
        raise NoteError(f"{target!r} is not in the line below its note: {line.strip()}")
    return Note(offset + found.start(), offset + found.end(), text.strip())
