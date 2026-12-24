"""Renders the tokens of one chapter to HTML.

Created in December 2026 for the book generator. No files are written here;
`web` does that and passes in the finished formulas.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML
from markdown_it.token import Token
from pygments.formatters.html import HtmlFormatter

from .config import ROOT
from .full_code import FullCode
from .highlight import MARK_END, MARK_START, highlight_code
from .model import (
    Book,
    Chapter,
    is_badge,
    local_image,
    plain_text,
    slugify,
    widget_anchor,
)

MathKey = tuple[str, bool]  # TeX, display mode


@dataclass
class Heading:
    level: int
    id: str
    html: str


@dataclass
class Page:
    title: str = ""
    body: str = ""
    headings: list[Heading] = field(default_factory=list)


class WebRenderer(RendererHTML):
    """One instance renders one chapter."""

    def __init__(self, book: Book, chapter: Chapter, math: dict[MathKey, str]):
        super().__init__()  # registers the methods below by their name
        self._book = book
        self._chapter = chapter
        self._math = math
        self._page = Page()
        self._parts: dict[str, str] = {}  # code of earlier blocks -> its id
        self._ids: set[str] = set()
        self._link_ends: list[str] = []
        self._sections = _section_sources(book, chapter)

    def render_page(self, tokens: Sequence[Token]) -> Page:
        self._page.body = self.render(tokens, MarkdownIt().options, {})
        return self._page

    # --- headings and links -------------------------------------------------

    def heading_open(self, tokens, idx, options, env) -> str:
        token, inline = tokens[idx], tokens[idx + 1]
        slug = unique = slugify(plain_text(inline))
        number = 1
        while unique in self._ids:
            unique = f"{slug}-{number}"
            number += 1
        self._ids.add(unique)
        html = self.renderInline(inline.children or [], options, env)
        anchors = token.meta.get("anchors", [])
        spans = "".join(f'<span id="{a}" class="anchor"></span>' for a in anchors)
        if not self._page.title:
            token.tag = "h1"
            self._page.title = plain_text(inline)
            return f'{spans}<h1 id="{unique}">'
        level = max(int(token.tag[1]) - 1, 2)  # `###` is the first level below h1
        tokens[idx + 2].tag = token.tag = f"h{level}"
        tokens[idx + 2].meta["id"] = (anchors or [unique])[0]
        tokens[idx + 2].meta["source"] = (
            self._sections.pop(0) if level == 2 and self._sections else ""
        )
        self._page.headings.append(Heading(level, (anchors or [unique])[0], html))
        return f'{spans}<h{level} id="{unique}">'

    def heading_close(self, tokens, idx, options, env) -> str:
        token = tokens[idx]
        if "id" not in token.meta:
            return "</h1>\n"
        links = f' <a class="permalink" data-pagefind-ignore href="#{token.meta["id"]}" aria-label="Link to this section">#</a>'
        if token.meta["source"]:
            links += f' <a class="edit-section" data-pagefind-ignore href="{token.meta["source"]}">Edit section</a>'
        return f"{links}</{token.tag}>\n"

    def anchors(self, tokens, idx, options, env) -> str:
        names = tokens[idx].meta["anchors"]
        return "".join(f'<span id="{n}" class="anchor"></span>' for n in names) + "\n"

    def link_open(self, tokens, idx, options, env) -> str:
        href = str(tokens[idx].attrGet("href"))
        number = self._book.figures.get(href[1:])
        self._link_ends.append(f" (Figure&nbsp;{number})</a>" if number else "</a>")
        if not href.startswith("#"):
            return f'<a href="{escape(href)}">'
        name = href[1:]
        target = self._book.find_anchor(name)
        if target is None or target is self._chapter:
            return f'<a href="#{name}">'
        if not target.info.in_build:
            return f'<a href="{self._book.live_link(target.info, name)}">'
        return f'<a href="{target.info.page}#{name}">'

    def link_close(self, tokens, idx, options, env) -> str:
        return self._link_ends.pop()

    # --- images, code, math -------------------------------------------------

    def image(self, tokens, idx, options, env) -> str:
        src = str(tokens[idx].attrGet("src"))
        return self._img(src, plain_text(tokens[idx]))

    def image_block(self, tokens, idx, options, env) -> str:
        meta = tokens[idx].meta
        img = self._img(meta["src"], meta.get("alt", ""))
        if "href" not in meta:
            return f'<div class="figure">{img}</div>\n'
        link = f'<a href="{escape(meta["href"])}">'
        caption = f"<figcaption>{link}{escape(meta['caption'])}</a></figcaption>"
        return f'<figure class="linked">{link}{img}</a>{caption}</figure>\n'

    def figures(self, tokens, idx, options, env) -> str:
        figures = tokens[idx].children
        html = "".join(self._figure(figure, options, env) for figure in figures)
        return html if len(figures) == 1 else f'<div class="figures">\n{html}</div>\n'

    def _figure(self, token: Token, options, env) -> str:
        picture, caption = (
            self.renderInline(part.children or [], options, env)
            for part in token.children or []
        )
        name = "".join(f' id="{anchor}"' for anchor in token.meta["anchors"])
        number = f"<b>Figure {token.meta['number']}:</b>"
        return (
            f'<figure class="captioned"{name}>{picture}\n'
            f"<figcaption>{number} {caption}</figcaption></figure>\n"
        )

    def _img(self, src: str, alt: str) -> str:
        if is_badge(src):
            return escape(alt)
        path = local_image(src)
        # Chapters name the PNG of a plot. An SVG that they name themselves comes
        # from elsewhere: its ids and colors only work in a file of its own.
        is_svg = path is not None and path.suffix == ".svg"
        if path and not is_svg and path.with_suffix(".svg").is_file():
            return inline_plot(path.with_suffix(".svg"), alt)
        url = path.relative_to(ROOT).as_posix() if path else src
        return f'<img src="{escape(url)}" alt="{escape(alt)}">'

    def fence(self, tokens, idx, options, env) -> str:
        token = tokens[idx]
        language = token.info.strip()
        formatter = HtmlFormatter(cssclass="code", wrapcode=True)
        notes = token.children or []  # `notes.js` shows them
        names = sorted(
            (*place, _name_tag(number, bool(note.meta["main"] and not repeated)))
            for number, note in enumerate(notes)
            for repeated, place in enumerate(note.meta.get("places", []))
        )
        marks = [(start, end) for start, end, _ in names]
        html = highlight_code(token.content, language, formatter, marks)
        tags = iter(names)
        html = re.sub(MARK_START, lambda _: next(tags)[2], html)
        html = html.replace(MARK_END, "</span>")
        lines = html.split("\n")
        full = token.meta.get("full")
        shows_full = full is not None and full.is_worth_showing
        for number in full.dropped if shows_full else ():
            lines[number] = f'<span class="dropped">{lines[number]}</span>'
        for number, note in enumerate(notes):
            if note.type == "note":
                lines[note.meta["line"]] += (
                    f'<button class="line-note" type="button" data-note="{number}"'
                    ' aria-label="Explain this line" hidden></button>'
                )
        html = "\n".join(lines)
        if notes:
            items = "".join(self._note(note, options, env) for note in notes)
            html += f'<div class="note-texts" data-pagefind-ignore hidden>{items}</div>'
        if shows_full:
            html = self._earlier_code(full) + html
        kind = "" if language else " output"
        return f'<div class="listing{kind}">{html}</div>\n'

    def _earlier_code(self, full: FullCode) -> str:
        """What `full-code.js` unfolds. Blocks share the parts, each once a page."""
        html = ""
        for part in full.parts:
            if part not in self._parts:
                self._parts[part] = f"part-{len(self._parts)}"
                code = highlight_code(part, "python", HtmlFormatter(nowrap=True))
                html += f'<template data-pagefind-ignore id="{self._parts[part]}">{code}</template>'
        ids = " ".join(self._parts[part] for part in full.parts)
        lines = full.before.count("\n")
        return (
            f'{html}<button data-pagefind-ignore class="unfold" type="button" data-parts="{ids}"'
            f' data-lines="{lines}" aria-expanded="false" hidden></button>'
        )

    def _note(self, note: Token, options, env) -> str:
        text = self.renderInline(note.children or [], options, env)
        html = f'<div class="text">{text}</div>' if text else ""
        if note.type == "card":
            code = highlight_code(note.content, "python", HtmlFormatter(nowrap=True))
            html = f'<div class="code">{code.strip()}</div>{html}'
        return f"<div>{html}</div>"

    def math_inline(self, tokens, idx, options, env) -> str:
        return self._math.get((tokens[idx].content, False), "")

    def math_block(self, tokens, idx, options, env) -> str:
        html = self._math.get((tokens[idx].content, True), "")
        return f'<div class="math" tabindex="0">{html}</div>\n'

    # --- blocks of the primer -----------------------------------------------

    def callout_open(self, tokens, idx, options, env) -> str:
        meta = tokens[idx].meta
        title = escape(meta["title"])
        return (
            f'<aside class="callout {meta["kind"]}">'
            f'<img src="static/platypus/{meta["kind"]}.webp" alt="">'
            f'<div><p class="callout-title">{title}</p>\n'
        )

    def callout_close(self, tokens, idx, options, env) -> str:
        return "</div></aside>\n"

    def details_open(self, tokens, idx, options, env) -> str:
        summary = escape(tokens[idx].meta["summary"])
        return f"<details><summary>{summary}</summary>\n"

    def details_close(self, tokens, idx, options, env) -> str:
        return "</details>\n"

    def widget_open(self, tokens, idx, options, env) -> str:
        name, _, argument = tokens[idx].meta["name"].partition("/")
        extra = f' data-argument="{escape(argument)}"' if argument else ""
        anchor = escape(widget_anchor(tokens[idx].meta["name"]))
        return (
            f'<div class="widget" id="{anchor}" data-widget="{escape(name)}"{extra}>\n'
        )

    def widget_close(self, tokens, idx, options, env) -> str:
        return "</div>\n"

    def table_open(self, tokens, idx, options, env) -> str:
        return '<div class="table"><table>\n'

    def table_close(self, tokens, idx, options, env) -> str:
        return "</table></div>\n"

    def html_block(self, tokens, idx, options, env) -> str:
        html = tokens[idx].content
        tags = set(re.findall(r"</?([a-zA-Z]+)", html))
        if unknown := tags - {"ol", "li", "em", "a"}:
            self._book.report(self._chapter, f"HTML not supported: {sorted(unknown)}")
        return html

    def html_inline(self, tokens, idx, options, env) -> str:
        self._book.report(self._chapter, f"HTML in text: {tokens[idx].content}")
        return ""


def inline_plot(path: Path, alt: str) -> str:
    """A plot as part of the page, so that it follows the light or dark theme.

    `python -m plots` writes these files, see `plots/output.py`.
    """
    if alt.endswith(".png"):  # some chapters only repeat the name of the file
        alt = Path(alt).stem.replace("_", " ")
    attributes = f'class="plot" role="img" aria-label="{escape(alt)}"'
    svg = path.read_text(encoding="utf-8").strip()
    return svg.replace("<svg ", f"<svg {attributes} data-pagefind-ignore ", 1)


def _name_tag(number: int, stands_out: bool) -> str:
    kind = "name main" if stands_out else "name"
    return f'<span class="{kind}" data-note="{number}">'


def _section_sources(book: Book, chapter: Chapter) -> list[str]:
    """Edit links per section, for a chapter that is maintained in LaTeX."""
    if chapter.info.manuscript is None:
        return []
    folder = chapter.info.manuscript
    base = f"{book.config.repository}/edit/main/manuscripts/{folder.name}"
    files = sorted((folder / "sections").glob("*.tex"))
    # The generated chapter ends with one extra section, the references.
    return [f"{base}/sections/{f.name}" for f in files] + [f"{base}/references.bib"]
