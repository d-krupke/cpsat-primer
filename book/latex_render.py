"""Renders the tokens of one Markdown chapter to LaTeX.

Created in December 2026 for the book generator. The commands and environments
used here are defined in `templates/book.tex` and in the preamble of the search
core manuscript, whose callouts it shares.
"""

import re
from collections.abc import Sequence
from pathlib import Path

from markdown_it.token import Token
from pygments.formatters.latex import LatexFormatter

from .highlight import LightStyle, highlight_code
from .latex_text import (
    breakable,
    code_symbols,
    column_widths,
    escape_tex,
    escape_url,
    label,
    latex_table,
)
from .model import Book, Chapter, is_badge, local_image, plain_text

# Callout -> environment of the manuscript preamble; `video` is in book.tex.
_CALLOUTS = {"tip": "tip", "info": "info", "warning": "warning", "book": "book"}
_CALLOUTS |= {"log": "log", "tune": "param", "video": "video"}
_LEVELS = {3: "section", 4: "subsection", 5: "subsubsection"}
PYGMENTS_OPTIONS = "breaklines,breakanywhere,breaksymbolleft={},fontsize=\\footnotesize"


class LatexRenderer:
    """One instance renders one chapter; a method per token type does the work."""

    def __init__(self, book: Book, chapter: Chapter):
        self._book = book
        self._chapter = chapter
        self._seen_title = False
        self._links: list[str] = []  # what to write when a link closes
        self._in_heading = False
        self._callout = ""  # environment of the open callout
        self.images: set[Path] = set()

    def render(self, tokens: Sequence[Token]) -> str:
        tokens = list(tokens)
        if tokens and tokens[-1].type == "hr":  # separates chapters in the README
            tokens.pop()
        return self._render(tokens)

    def _render(self, tokens: Sequence[Token]) -> str:
        parts = []
        for i, token in enumerate(tokens):
            handler = getattr(self, f"_{token.type}", None)
            if handler is None:
                self._book.report(
                    self._chapter, f"cannot put {token.type} into the PDF"
                )
            else:
                parts.append(handler(token, tokens, i))
        return "".join(parts)

    # --- text -----------------------------------------------------------------

    def _inline(self, token, tokens, i) -> str:
        if token.meta.get("in_table"):  # already rendered by `_table_open`
            return ""
        return self._render(token.children or [])

    def _text(self, token, tokens, i) -> str:
        if self._in_heading:
            return escape_tex(token.content)
        words = re.split(r"(\s+)", token.content)  # only paths are that long
        return "".join(
            breakable(escape_tex(w)) if len(w) > 30 else escape_tex(w) for w in words
        )

    def _softbreak(self, token, tokens, i) -> str:
        return "\n"

    def _hardbreak(self, token, tokens, i) -> str:
        return "\\\\\n"

    def _strong_open(self, token, tokens, i) -> str:
        return r"\textbf{"

    def _em_open(self, token, tokens, i) -> str:
        return r"\emph{"

    def _s_open(self, token, tokens, i) -> str:
        return r"\sout{"

    def _strong_close(self, token, tokens, i) -> str:
        return "}"

    _em_close = _s_close = _strong_close

    def _code_inline(self, token, tokens, i) -> str:
        text = code_symbols(escape_tex(token.content))
        if not self._in_heading:
            text = breakable(text)
        return rf"\texttt{{{text}}}"

    def _math_inline(self, token, tokens, i) -> str:
        if self._in_heading:
            return (
                rf"\texorpdfstring{{${token.content}$}}{{{escape_tex(token.content)}}}"
            )
        return f"${token.content}$"

    def _math_block(self, token, tokens, i) -> str:
        return f"\\[\n{token.content.strip()}\n\\]\n"

    def _link_open(self, token, tokens, i) -> str:
        href = str(token.attrGet("href"))
        if href.startswith("#"):
            target = self._book.find_anchor(href[1:])
            if target and target.info.in_build:
                self._links.append(rf"}}~\seepage{{{label(href[1:])}}}")
                return rf"\hyperref[{label(href[1:])}]{{"
            href = self._book.live_link(target.info, href[1:]) if target else href
        self._links.append("}")
        return rf"\weblink{{{escape_url(href)}}}{{"

    def _link_close(self, token, tokens, i) -> str:
        return self._links.pop()

    # --- blocks ---------------------------------------------------------------

    def _paragraph_open(self, token, tokens, i) -> str:
        return ""

    def _paragraph_close(self, token, tokens, i) -> str:
        return "\n" if token.hidden else "\n\n"

    def _heading_open(self, token, tokens, i) -> str:
        self._in_heading = True
        if not self._seen_title:  # `book.toml` has the short title, as on the web
            tokens[i + 1].children = [
                Token("text", "", 0, content=self._chapter.info.title)
            ]
            return "\\chapter{"
        command = _LEVELS.get(int(token.tag[1]), "paragraph")
        return f"\\{command}{{"

    def _heading_close(self, token, tokens, i) -> str:
        self._in_heading = False
        self._seen_title = True
        anchors = tokens[i - 2].meta.get("anchors", [])
        return "}" + "".join(f"\\label{{{label(a)}}}" for a in anchors) + "\n\n"

    def _anchors(self, token, tokens, i) -> str:
        labels = "".join(f"\\label{{{label(a)}}}" for a in token.meta["anchors"])
        return f"\\phantomsection{labels}\n"

    def _bullet_list_open(self, token, tokens, i) -> str:
        return "\\begin{itemize}\n"

    def _bullet_list_close(self, token, tokens, i) -> str:
        return "\\end{itemize}\n\n"

    def _ordered_list_open(self, token, tokens, i) -> str:
        return f"\\begin{{enumerate}}[start={token.attrGet('start') or 1}]\n"

    def _ordered_list_close(self, token, tokens, i) -> str:
        return "\\end{enumerate}\n\n"

    def _list_item_open(self, token, tokens, i) -> str:
        return "\\item{} "

    def _list_item_close(self, token, tokens, i) -> str:
        return ""

    def _hr(self, token, tokens, i) -> str:
        return "\\sectionbreak\n\n"

    def _blockquote_open(self, token, tokens, i) -> str:
        return "\\begin{sidenote}\n"

    def _blockquote_close(self, token, tokens, i) -> str:
        return "\\end{sidenote}\n\n"

    def _callout_open(self, token, tokens, i) -> str:
        # The empty first option keeps the box where it is instead of floating.
        kind, title = token.meta["kind"], escape_tex(token.meta["title"])
        options = "[]" if kind in ("log", "tune") else f"[][{title}]"
        self._callout = f"platypus{_CALLOUTS[kind]}"
        return f"\\begin{{{self._callout}}}{options}\n"

    def _callout_close(self, token, tokens, i) -> str:
        return f"\\end{{{self._callout}}}\n\n"

    def _fence(self, token, tokens, i) -> str:
        language = token.info.strip()
        formatter = LatexFormatter(style=LightStyle, verboptions=PYGMENTS_OPTIONS)
        code = code_symbols(highlight_code(token.content, language, formatter))
        environment = "codelisting" if language else "codeoutput"
        return f"\\begin{{{environment}}}\n{code}\\end{{{environment}}}\n\n"

    def _details_open(self, token, tokens, i) -> str:
        return f"\\foldedpart{{{escape_tex(token.meta['summary'])}}}\n\n"

    def _details_close(self, token, tokens, i) -> str:
        return ""

    def _widget_open(self, token, tokens, i) -> str:
        return ""

    def _widget_close(self, token, tokens, i) -> str:
        return f"\\webwidget{{{self._book.live_link(self._chapter.info)}}}\n\n"

    # --- images and tables ------------------------------------------------------

    def _image(self, token, tokens, i) -> str:
        return self._picture(str(token.attrGet("src")), plain_text(token))

    def _image_block(self, token, tokens, i) -> str:
        meta = token.meta
        picture = self._picture(meta["src"], meta.get("alt", ""))
        if "href" not in meta:
            return f"{picture}\n\n"
        link = (
            rf"\weblink{{{escape_url(meta['href'])}}}{{{escape_tex(meta['caption'])}}}"
        )
        return f"\\captionedimage{{{picture}}}{{{link}}}\n\n"

    def _picture(self, src: str, alt: str) -> str:
        path = local_image(src)
        if path is None:  # on the web only; its text usually is a link to it
            return escape_tex(alt if is_badge(src) else f"[Image: {alt}]")
        if path.with_suffix(".pdf").is_file():
            path = path.with_suffix(".pdf")
        self.images.add(path)
        name = path.name if path.suffix == ".pdf" else f"{path.stem}.png"
        return f"\\bookimage{{images/{name}}}"

    def _table_open(self, token, tokens, i) -> str:
        """Render the whole table here; `_skip` ignores the tokens it is made of."""
        rows: list[list[Token]] = []
        for other in tokens[i:]:
            if other.type == "tr_open":
                rows.append([])
            elif other.type == "inline":
                rows[-1].append(other)
                other.meta["in_table"] = True
            elif other.type == "table_close":
                break
        cells = [[self._render(c.children or []) for c in row] for row in rows]
        if len(rows[0]) == 1:  # a picture and its caption
            picture, *caption = [row[0] for row in cells]
            return f"\\captionedimage{{{picture}}}{{{' '.join(caption)}}}\n\n"
        texts = [[plain_text(cell) for cell in row] for row in rows]
        return latex_table(cells, column_widths(texts))

    def _skip(self, token, tokens, i) -> str:
        return ""

    _thead_open = _thead_close = _tbody_open = _tbody_close = _table_close = _skip
    _tr_open = _tr_close = _th_open = _th_close = _td_open = _td_close = _skip
