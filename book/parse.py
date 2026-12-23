"""Turns the Markdown of one chapter into tokens that every output can render.

Created in December 2026 for the book generator. markdown-it does the parsing;
this module adds what is specific to the primer:

- `<!-- only: web, pdf -->` ... `<!-- /only -->` limits text to some outputs
  (the older START/STOP_SKIP_FOR_README markers mean `only: web, pdf`)
- `<!-- widget: name -->` ... `<!-- /widget -->` wraps the static version of an
  interactive element
- `> [!TIP]`, `> :reference:`, ... become `callout` tokens
- `<a name="x"></a>` becomes the anchor of the heading that follows it
- `<details><summary>` becomes `details` tokens, a centered `<p>` with an image
  an `image_block` with link and caption
- `<!-- pdf: size=tiny -->` is a layout hint for the next block, see `hints`
- a table of pictures and captions becomes `figures`, see `figures`
- `#:` comments in Python code become `note` tokens, the `children` of the
  `fence`; they are explained in `notes`, and `hovers` adds `card` tokens
- `$...$` and ```` ```math ```` become math tokens with plain TeX

All other comments (e.g. the `snippet:` markers of the tests) are dropped.
"""

import re
from collections.abc import Sequence
from copy import deepcopy
from functools import cache
from html.parser import HTMLParser

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token
from mdit_py_plugins.dollarmath import dollarmath_plugin

from .callouts import BY_MARKER
from .figures import FigureError, group_figures
from .hints import Hint, HintError, attach_hint, parse_hint
from .notes import NoteError, split_notes

OUTPUTS = frozenset({"readme", "web", "pdf"})

_COMMENT = re.compile(r"<!--(.*?)-*-->", re.DOTALL)
_ANCHOR = re.compile(r'<a\s+name="([^"]+)"\s*>(?:\s*</a>)?')
_DETAILS = re.compile(r"<details>\s*<summary>(.*?)</summary>", re.DOTALL)
# The text of a callout starts on the next line or right after the marker.
_MARKER = re.compile(r"(\[!\w+\]|:\w+:)(?:\s+|$)")
_TITLE = re.compile(r"\*\*(.+?)\*\*")


class ParseError(ValueError):
    """The chapter uses a marker incorrectly."""


def parse_marker(comment: str) -> tuple[str, str] | None:
    """The meaning of an HTML comment, or None if it is just a comment."""
    text = " ".join(comment.split())
    if text == "START_SKIP_FOR_README":
        return "only_open", "web, pdf"
    if text == "STOP_SKIP_FOR_README" or text == "/only":
        return "only_close", ""
    if text == "/widget":
        return "widget_close", ""
    if match := re.fullmatch(r"(only|widget):\s*(.+)", text):
        return f"{match[1]}_open", match[2]
    if match := re.fullmatch(r"pdf:\s*(.*)", text):
        return "pdf_hint", match[1]
    return None


def parse_outputs(text: str) -> frozenset[str]:
    outputs = frozenset(name.strip() for name in text.split(","))
    if unknown := outputs - OUTPUTS:
        raise ParseError(f"unknown output in `only`: {', '.join(sorted(unknown))}")
    return outputs


def normalize_math(tex: str) -> str:
    """Undo the extra backslashes GitHub needs around brackets and braces."""
    return re.sub(r"\\\\([{}])", r"\\\1", re.sub(r"\\([\[\]])", r"\1", tex)).strip()


@cache
def _markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"typographer": True})
    md.enable(["table", "strikethrough", "smartquotes"])
    md.use(dollarmath_plugin, allow_labels=False, double_inline=False)
    md.core.ruler.after("block", "primer_blocks", _blocks_rule)
    return md


def parse_inline(text: str) -> list[Token]:
    """The tokens of a text without paragraphs."""
    return _markdown().parseInline(text)[0].children or []


def parse_markdown(text: str, *, doubled_backslashes: bool = False) -> list[Token]:
    """Parse one chapter.

    `doubled_backslashes` is for the chapter generated from LaTeX, which writes
    every backslash in math twice because mdBook needs it.
    """
    try:
        tokens = group_figures(_markdown().parse(text))
        for token in _walk(tokens):
            if token.type == "fence" and token.info.strip() == "python":
                _attach_notes(token)
    except (FigureError, HintError, NoteError) as error:
        raise ParseError(str(error)) from error
    for token in _walk(tokens):
        if token.type in ("math_inline", "math_block"):
            if doubled_backslashes:
                token.content = token.content.replace("\\\\", "\\").strip()
            elif token.type == "math_inline":
                token.content = normalize_math(token.content)
    _check_balance(tokens)
    return tokens


def _attach_notes(fence: Token) -> None:
    fence.content, notes = split_notes(fence.content)
    fence.children = [
        Token(
            "note",
            "",
            0,
            content=note.text,
            children=parse_inline(note.text),
            meta={"line": note.line},
        )
        for note in notes
    ]


def for_output(tokens: Sequence[Token], output: str) -> list[Token]:
    """The tokens one output should render, without the `only` markers.

    These are copies, so that renderers may change them.
    """
    result: list[Token] = []
    skipping = False
    for token in tokens:
        if token.type == "only_open":
            skipping = output not in token.meta["outputs"]
        elif token.type == "only_close":
            skipping = False
        elif not skipping:
            result.append(deepcopy(token))
    if result and result[-1].type == "hr":  # separates chapters in the README
        result.pop()
    return result


def _walk(tokens: Sequence[Token]):
    for token in tokens:
        yield token
        yield from _walk(token.children or [])


def _blocks_rule(state: StateCore) -> None:
    """Runs between block and inline parsing, so text can still be adjusted."""
    result: list[Token] = []
    pending_anchors: list[str] = []
    hint: Hint | None = None
    tokens = state.tokens
    callout_levels: list[int] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.type == "paragraph_open":
            names = _only_anchors(tokens[i + 1].content)
            if names:
                pending_anchors += names
                i += 3
                continue
        if pending_anchors:
            if token.type == "heading_open":
                token.meta["anchors"] = pending_anchors
            else:
                result.append(
                    Token("anchors", "", 0, meta={"anchors": pending_anchors})
                )
            pending_anchors = []

        if hint:
            attach_hint(hint, tokens, i)
            hint = None

        if token.type == "html_block":
            for new in _html_block(token):
                if new.type == "pdf_hint":
                    hint = new.meta["hint"]
                else:
                    result.append(new)
        elif token.type == "fence" and token.info.strip() == "math":
            token.type = "math_block"
            result.append(token)
        elif token.type == "code_block":  # indented instead of fenced
            token.type = "fence"
            result.append(token)
        elif token.type == "blockquote_open" and _open_callout(tokens, i):
            callout_levels.append(token.level)
            result.append(token)
            if not tokens[i + 2].content:  # the marker stood alone
                i += 3
        elif (
            token.type == "blockquote_close"
            and callout_levels
            and callout_levels[-1] == token.level
        ):
            callout_levels.pop()
            token.type = "callout_close"
            result.append(token)
        else:
            result.append(token)
        i += 1
    if hint:
        attach_hint(hint, tokens, i)
    if pending_anchors:
        result.append(Token("anchors", "", 0, meta={"anchors": pending_anchors}))
    state.tokens = result


def _only_anchors(text: str) -> list[str]:
    """Anchor names if the paragraph consists of nothing else."""
    return [] if _ANCHOR.sub("", text).strip() else _ANCHOR.findall(text)


def _open_callout(tokens: list[Token], i: int) -> bool:
    """Turn the quote at `i` into a callout if it starts with a marker."""
    if tokens[i + 1].type != "paragraph_open":
        return False
    inline = tokens[i + 2]
    match = _MARKER.match(inline.content)
    if not match:
        return False
    if match[1] not in BY_MARKER:
        raise ParseError(f"unknown callout {match[1]}")
    kind, title = BY_MARKER[match[1]].kind, BY_MARKER[match[1]].title
    rest = inline.content[match.end() :]
    if match := _TITLE.fullmatch(rest.strip()):
        title, rest = match[1], ""
    inline.content = rest
    tokens[i].type = "callout_open"
    tokens[i].meta = {"kind": kind, "title": title}
    return True


def _html_block(token: Token) -> list[Token]:
    result: list[Token] = []
    for comment in _COMMENT.findall(token.content):
        marker = parse_marker(comment)
        if marker is None:
            continue
        kind, value = marker
        meta: dict = {}
        if kind == "only_open":
            meta = {"outputs": parse_outputs(value)}
        elif kind == "widget_open":
            meta = {"name": value}
        elif kind == "pdf_hint":
            meta = {"hint": parse_hint(value)}
        result.append(Token(kind, "", 0, meta=meta))
    rest = _COMMENT.sub("", token.content).strip()
    if rest.startswith("<img") and rest.count("<") == 1:
        result.append(Token("image_block", "img", 0, meta=_attributes(rest)))
    elif rest.startswith('<p align="center">') and rest.count("<img") == 1:
        meta = _attributes(rest)  # including the `href` of the link around it
        meta["caption"] = " ".join(re.sub(r"<[^>]+>", "", rest).split())
        result.append(Token("image_block", "img", 0, meta=meta))
    elif match := _DETAILS.fullmatch(rest):
        summary = " ".join(match[1].split())
        result.append(Token("details_open", "", 0, meta={"summary": summary}))
    elif rest == "</details>":
        result.append(Token("details_close", "", 0))
    elif rest:
        token.content = rest + "\n"
        result.append(token)
    return result


def _attributes(html: str) -> dict[str, str]:
    found: dict[str, str] = {}

    class Reader(HTMLParser):
        def handle_starttag(self, tag, attrs):
            found.update({key: value or "" for key, value in attrs})

    Reader().feed(html)
    return found


def _check_balance(tokens: Sequence[Token]) -> None:
    for kind in ("only", "widget", "details"):
        is_open = False
        for token in tokens:
            if token.type == f"{kind}_open":
                if is_open:
                    raise ParseError(f"`{kind}` blocks cannot be nested")
                is_open = True
            elif token.type == f"{kind}_close":
                if not is_open:
                    raise ParseError(f"`/{kind}` without a start")
                is_open = False
        if is_open:
            raise ParseError(f"`{kind}` block is never closed")
