"""Joins the parsed chapters into one book and resolves links between them.

Created in December 2026 for the book generator. The outputs only talk to
`Book`; problems that a reader would notice (dead links, missing images, text
an output cannot render) are collected in `Book.problems` and fail the build.
"""

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it.token import Token

from .api_notes import load_api_notes
from .config import ROOT, BookConfig, ChapterInfo
from .figures import number_figures
from .full_code import FullCodes
from .parse import ParseError, parse_markdown
from .snippets import documented_snippets

_IMAGE_URLS = (
    "https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/",
    "https://github.com/d-krupke/cpsat-primer/blob/main/",
)


@dataclass
class Chapter:
    info: ChapterInfo
    text: str
    tokens: list[Token]
    anchors: Counter[str]  # with the number of times each one exists


@dataclass
class Book:
    config: BookConfig
    chapters: list[Chapter]  # all of them; see `built`
    problems: list[str] = field(default_factory=list)
    figures: dict[str, str] = field(default_factory=dict)  # anchor -> number
    cards: int = 0  # explanations of names in code

    @property
    def built(self) -> list[Chapter]:
        return [chapter for chapter in self.chapters if chapter.info.in_build]

    def find_anchor(self, name: str) -> Chapter | None:
        return next((c for c in self.chapters if name in c.anchors), None)

    def live_link(self, chapter: ChapterInfo, anchor: str = "") -> str:
        return f"{self.config.live_url}{chapter.page}" + (
            f"#{anchor}" if anchor else ""
        )

    def report(self, chapter: Chapter, message: str) -> None:
        problem = f"{chapter.info.path}: {message}"
        if problem not in self.problems:
            self.problems.append(problem)


def walk(tokens: Sequence[Token]) -> Iterator[Token]:
    """All tokens, including those inside of text."""
    for token in tokens:
        yield token
        yield from walk(token.children or [])


def plain_text(token: Token) -> str:
    """The text of a heading or image description without formatting."""
    kinds = ("text", "code_inline", "math_inline")
    return "".join(t.content for t in walk([token]) if t.type in kinds)


def heading_id(heading: Token) -> str:
    """The id as mdBook generates it, so existing deep links still work."""
    # mdBook got formulas as `\\( x \\)`, so their spaces became hyphens, too.
    text = "".join(
        f"( {t.content} )" if t.type == "math_inline" else plain_text(t)
        for t in walk([heading])
        if not t.children
    )
    kept = re.sub(r"[^\w\s-]", "", text.strip().lower())
    return re.sub(r"\s", "-", kept)


def widget_anchor(name: str) -> str:
    """Where `<!-- widget: name -->` is on its page; the links in the PDF use it."""
    return f"widget-{name.replace('/', '-')}"


def local_image(url: str) -> Path | None:
    """The file in the repository behind an image URL, or None if external."""
    url = url.removesuffix("?raw=true")
    for prefix in _IMAGE_URLS:
        if url.startswith(prefix):
            return ROOT / url.removeprefix(prefix)
    return None


def is_badge(url: str) -> bool:
    """Badges are links dressed up for GitHub; the book writes their text."""
    return url.startswith("https://img.shields.io/")


def load_book(config: BookConfig, root: Path = ROOT, *, hovers: bool = False) -> Book:
    """`hovers` adds the cards of `hovers.py`, which only the website shows."""
    book = Book(config, [])
    for info in config.chapters:
        text = (root / info.path).read_text(encoding="utf-8")
        for insert in config.inserts:
            if insert.chapter == info.id:
                if text.count(insert.before) != 1:
                    raise ValueError(f"insert does not match once: {insert.before!r}")
                text = text.replace(insert.before, f"{insert.text}\n\n{insert.before}")
        try:
            tokens = parse_markdown(text, doubled_backslashes=bool(info.manuscript))
        except ParseError as error:
            raise ParseError(f"{info.path}: {error}") from error
        anchors = Counter(re.findall(r'<(?:a name|li id)="([^"]+)"', text))
        book.chapters.append(Chapter(info, text, tokens, anchors))
    for number, chapter in enumerate(book.built, start=1):
        book.figures |= number_figures(chapter.tokens, number)
    for chapter in book.built:
        codes = FullCodes(documented_snippets())
        for token in python_blocks(chapter):
            token.meta["full"] = codes.add(token.content)
    if hovers:
        _add_hovers(book)
    _check(book)
    return book


def _add_hovers(book: Book) -> None:
    # Imported here so that the README and the PDF need no type checker.
    from .hovers import Hovers
    from .ty_server import TypeServer

    with TypeServer() as server:
        finder = Hovers(server, load_api_notes())
        for chapter in book.built:
            for token in python_blocks(chapter):
                book.cards += finder.add_cards(
                    token, token.meta["full"], explain_api=chapter.info.api_notes
                )


def python_blocks(chapter: Chapter) -> list[Token]:
    return [
        token
        for token in walk(chapter.tokens)
        if token.type == "fence" and token.info.strip() == "python"
    ]


def _check(book: Book) -> None:
    owners: dict[str, str] = {}
    for chapter in book.chapters:
        for anchor, count in chapter.anchors.items():
            if count > 1:
                book.report(chapter, f"anchor #{anchor} exists {count} times")
            if anchor in owners:
                book.report(
                    chapter, f"anchor #{anchor} also exists in {owners[anchor]}"
                )
            owners[anchor] = chapter.info.path
    for chapter in book.built:
        widgets = Counter(
            widget_anchor(token.meta["name"])
            for token in chapter.tokens
            if token.type == "widget_open"
        )
        for anchor, count in widgets.items():
            if count > 1:
                book.report(chapter, f"anchor #{anchor} exists {count} times")
        for token in walk(chapter.tokens):
            href = str(token.attrGet("href") or "")
            if href.startswith("#") and book.find_anchor(href[1:]) is None:
                book.report(chapter, f"link to unknown anchor {href}")
            if token.type in ("image", "image_block"):
                src = str(token.attrGet("src") or token.meta.get("src", ""))
                path = local_image(src)
                if path is None:
                    if not src.startswith("https://"):
                        book.report(chapter, f"image outside the repository: {src}")
                elif not path.is_file():
                    book.report(chapter, f"missing image {src}")
