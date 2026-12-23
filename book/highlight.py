"""Syntax highlighting shared by the website and the PDF.

Created in December 2026 for the book generator. The light colours are those of
the LaTeX manuscripts (`md_build/content_preamble.tex`), so code looks the same
in both outputs.
"""

from pygments import highlight
from pygments.formatter import Formatter
from pygments.lexers import get_lexer_by_name
from pygments.style import Style
from pygments.token import Comment, Keyword, Name, Number, Operator, String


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


def highlight_code(code: str, language: str, formatter: Formatter) -> str:
    """Raises `pygments.util.ClassNotFound` for an unknown language."""
    lexer = get_lexer_by_name(language or "text", stripnl=False)
    return highlight(code, lexer, formatter)
