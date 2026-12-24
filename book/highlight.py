"""Syntax highlighting shared by the website and the PDF.

Created in December 2026 for the book generator. The light colours are those of
the LaTeX manuscripts (`md_build/content_preamble.tex`), so code looks the same
in both outputs.
"""

from collections.abc import Iterable, Iterator, Sequence

from pygments import format
from pygments.formatter import Formatter
from pygments.lexers import get_lexer_by_name
from pygments.style import Style
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Text


class LightStyle(Style):
    background_color = "#F8F8F8"
    styles = {
        Keyword: "bold #0033B3",
        Name.Builtin: "#6A2570",
        Name.Decorator: "bold #735A12",
        String: "#B35C00",
        Number: "#1E7C50",
        Comment: "italic #6E737A",
        Operator.Word: "bold #0033B3",
    }


class DarkStyle(Style):
    background_color = "#12222D"
    styles = {
        Keyword: "bold #8AB4F8",
        Name.Builtin: "#D3A4E0",
        Name.Decorator: "bold #D9BE6B",
        String: "#F0AA62",
        Number: "#7FCFA4",
        Comment: "italic #93A1AB",
        Operator.Word: "bold #8AB4F8",
    }


# Private characters that no code contains, for the start and end of a mark
MARK_START, MARK_END = "\ue000", "\ue001"


def highlight_code(
    code: str,
    language: str,
    formatter: Formatter,
    marks: Sequence[tuple[int, int]] = (),
) -> str:
    """Raises `pygments.util.ClassNotFound` for an unknown language.

    `marks` are ranges of the code in ascending order. The result has
    `MARK_START` and `MARK_END` around them, never inside of the formatting.
    """
    lexer = get_lexer_by_name(language or "text", stripnl=False)
    return format(_marked(lexer.get_tokens(code), marks), formatter)


def _marked(tokens: Iterable, marks: Sequence[tuple[int, int]]) -> Iterator:
    cuts = [cut for a, b in marks for cut in ((a, MARK_START), (b, MARK_END))]
    position = 0
    for kind, text in tokens:
        while cuts and cuts[0][0] <= position + len(text):
            cut, mark = cuts[0]
            if mark == MARK_START and cut == position + len(text):
                break  # starts with the next token
            cuts.pop(0)
            before, text = text[: cut - position], text[cut - position :]
            position = cut
            if before:
                yield kind, before
            yield Text, mark
        position += len(text)
        if text:
            yield kind, text
