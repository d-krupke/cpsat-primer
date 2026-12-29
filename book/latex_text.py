"""Turns text, code and tables into LaTeX that fits on the page.

Created in December 2026 for the book generator, separate from the renderer
because nothing here knows about tokens or chapters.
"""

import re
from collections.abc import Sequence

_SPECIAL = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "%": r"\%",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    '"': r"\textquotedbl{}",
    "≥": r"\ensuremath{\ge}",
    "≤": r"\ensuremath{\le}",
    "\u2010": "-",
}
_MAX_ROWS = 12  # longer tables have to break across pages


def escape_tex(text: str) -> str:
    return "".join(_SPECIAL.get(char, char) for char in text)


def breakable(tex: str) -> str:
    """Let escaped code and paths break after separators and in long names or numbers."""
    tex = re.sub(r"(\\_|[.,(=/])(?=\S)", r"\1\\allowbreak{}", tex)
    tex = re.sub(  # long class names between their words
        r"[A-Za-z]{20,}",
        lambda m: re.sub(r"(?<=[a-z])(?=[A-Z])", r"\\allowbreak{}", m[0]),
        tex,
    )
    return re.sub(
        r"\d{16,}", lambda m: re.sub(r"(\d{4})", r"\1\\allowbreak{}", m[0]), tex
    )


def code_symbols(tex: str) -> str:
    """The monospace font of the book lacks these, so another one draws them."""
    return re.sub(r"[─│├└τρ≤≥]", r"\\codesymbol{\g<0>}", tex)


def escape_url(url: str) -> str:
    return re.sub(r"([%#&\\{}])", r"\\\1", url)


def label(anchor: str) -> str:
    """Anchors of the website become labels with a prefix of their own."""
    return f"web:{anchor}"


def column_widths(
    rows: Sequence[Sequence[str]], per_line: int = 85
) -> list[float] | None:
    """Shares of the line for the columns, or None if the table is small."""
    columns = [[row[c] for row in rows] for c in range(len(rows[0]))]
    longest = [max(map(len, column)) for column in columns]
    if sum(longest) <= per_line - 10 and len(rows) <= _MAX_ROWS:
        return None
    # Room for the longest word first (`breakable` splits at the same characters,
    # `per_line` of them fit on a line), the rest by the amount of text.
    words = [
        max(len(w) for text in col for w in re.split(r"[\s_./(,=]+", text))
        for col in columns
    ]
    floors = [(word + 2) / per_line for word in words]
    if sum(floors) >= 1:
        return [floor / sum(floors) for floor in floors]
    weights = [min(n, 60) for n in longest]
    spare = (1 - sum(floors)) / max(sum(weights), 1)
    return [f + spare * weight for f, weight in zip(floors, weights)]


def latex_table(
    cells: list[list[str]], widths: Sequence[float] | None, size: str = "small"
) -> str:
    head, *body = [" & ".join(row) + r" \\" for row in cells]
    columns = "l" * len(cells[0])
    if widths:
        columns = "".join(rf"L{{{width:.3f}}}" for width in widths)
    begin, end = rf"\begin{{tabular}}{{{columns}}}", r"\end{tabular}"
    if len(cells) <= _MAX_ROWS:
        lines = [rf"\begin{{center}}\{size}", begin, r"\toprule", head, r"\midrule"]
        lines += [*body, r"\bottomrule", end, r"\end{center}"]
    else:  # LaTeX cannot break a table inside of a box: one table for each row
        parts = [f"\\toprule\n{head}\n\\midrule", *body[:-1]]
        parts.append(f"{body[-1]}\n\\bottomrule")
        lines = [rf"\begin{{longrows}}\{size}"]
        # At least three rows stay together at the start and at the end.
        for row, part in enumerate(parts):
            keep = r"\nopagebreak" if row < 2 or row >= len(parts) - 3 else ""
            lines.append(f"{begin}\n{part}\n{end}\\par{keep}")
        lines.append(r"\end{longrows}")
    return "\n".join(lines) + "\n\n"
