"""Layout hints for the PDF, e.g. `<!-- pdf: size=tiny, columns=2 -->`.

Created in December 2026 for the book generator. A hint is a comment in front of
a table, list, or code block and applies to that block only; GitHub and the
website ignore it. Anything unknown is an error, as a typo would do nothing.

- `size=tiny`: font size, one of `SIZES` (tables, lists, code)
- `widths=1/2/4`: relative widths of the columns (tables)
- `landscape`: on a rotated page of its own (tables)
- `columns=2`: set in two to four columns (lists)

To add a hint, extend `parse_hint` and `_ALLOWED` here and use the value in
`latex_render`, which finds it in `token.meta["pdf"]`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields

from markdown_it.token import Token

# Name of the LaTeX font size -> characters of a table that fit on one line
SIZES = {"tiny": 140, "scriptsize": 115, "footnotesize": 98, "small": 85}

_LIST = {"size", "columns"}
_ALLOWED = {
    "table_open": {"size", "widths", "landscape"},
    "bullet_list_open": _LIST,
    "ordered_list_open": _LIST,
    "fence": {"size"},
}


class HintError(ValueError):
    """A hint is misspelled or in front of the wrong block."""


@dataclass(frozen=True)
class Hint:
    size: str = ""
    columns: int = 1
    widths: tuple[float, ...] = ()
    landscape: bool = False


NO_HINT = Hint()


def parse_hint(text: str) -> Hint:
    values: dict = {}
    for entry in text.split(","):
        key, _, value = (part.strip() for part in entry.partition("="))
        if key == "size" and value in SIZES:
            values[key] = value
        elif key == "columns" and value in ("2", "3", "4"):
            values[key] = int(value)
        elif key == "widths" and _shares(value):
            values[key] = _shares(value)
        elif key == "landscape" and not value:
            values[key] = True
        else:
            raise HintError(f"unknown hint `pdf: {entry.strip()}`")
    return Hint(**values)


def _shares(text: str) -> tuple[float, ...]:
    parts = text.split("/")
    if not all(part.isdecimal() and int(part) > 0 for part in parts):
        return ()
    return tuple(int(part) / sum(map(int, parts)) for part in parts)


def attach_hint(hint: Hint, tokens: Sequence[Token], i: int) -> None:
    """Give the hint to the block that starts at `i`, if it can use it."""
    token = tokens[i] if i < len(tokens) else None
    if token is None or token.type not in _ALLOWED:
        raise HintError("a `pdf:` hint must stand before a table, list, or code")
    used = {f.name for f in fields(hint) if getattr(hint, f.name) != f.default}
    if wrong := used - _ALLOWED[token.type]:
        raise HintError(f"`pdf: {', '.join(sorted(wrong))}` does not work here")
    if hint.widths:
        end = next(j for j in range(i, len(tokens)) if tokens[j].type == "tr_close")
        columns = sum(t.type == "th_open" for t in tokens[i:end])
        if columns != len(hint.widths):
            raise HintError(f"`pdf: widths` for a table with {columns} columns")
    token.meta["pdf"] = hint
