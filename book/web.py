"""Writes the website: one page per chapter plus an overview.

Created in December 2026 for the book generator. The result is a folder of
static files without any external dependency. Looks live in `static/*.css` and
`templates/`, behaviour in `static/site.js`.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from PIL import Image
from pygments.formatters.html import HtmlFormatter

from .callouts import CALLOUTS
from .config import ROOT
from .highlight import DarkStyle, LightStyle
from .model import Book, Chapter, local_image, walk
from .parse import for_output
from .web_hosting import write_hosting_files
from .web_licenses import write_licenses
from .web_render import MathKey, WebRenderer
from .web_widgets import copy_widgets

HERE = Path(__file__).parent


def render_math(book: Book) -> dict[MathKey, str]:
    """All formulas of the book, rendered in one go."""
    users: dict[MathKey, Chapter] = {}
    for chapter in book.built:
        for token in walk(for_output(chapter.tokens, "web")):
            if token.type in ("math_inline", "math_block"):
                key = (token.content, token.type == "math_block")
                users.setdefault(key, chapter)
    request = json.dumps([{"tex": tex, "display": display} for tex, display in users])
    done = subprocess.run(
        ["node", str(HERE / "katex_batch.mjs")],
        input=request,
        capture_output=True,
        text=True,
        check=True,
    )
    result = {}
    for (key, chapter), answer in zip(users.items(), json.loads(done.stdout)):
        if "error" in answer:
            book.report(chapter, f"formula {key[0]!r}: {answer['error']}")
        result[key] = answer.get("html", "")
    return result


def edit_url(book: Book, chapter: Chapter) -> str:
    if chapter.info.manuscript:
        folder = chapter.info.manuscript.name
        return f"{book.config.repository}/tree/main/manuscripts/{folder}/sections"
    return f"{book.config.repository}/edit/main/{chapter.info.path}"


def template_environment() -> Environment:
    """The files end in `.j2` because Prettier would break them as `.html`."""
    return Environment(
        loader=FileSystemLoader(HERE / "templates"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def build_site(book: Book, target: Path) -> dict[str, int]:
    """Write the site to `target` and return some counts for the log."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(HERE / "static", target / "static")
    _copy_libraries(target)
    _copy_widgets(book, target)
    images = _copy_images(book, target)
    covers = _write_covers(book, target)

    env = template_environment()
    shared = {"config": book.config, "live_link": book.live_link}
    math = render_math(book)
    built = book.built
    for i, chapter in enumerate(built):
        page = WebRenderer(book, chapter, math).render_page(
            for_output(chapter.tokens, "web")
        )
        page.body = _mark_first_image(page.body)
        html = env.get_template("chapter.html.j2").render(
            **shared,
            info=chapter.info,
            page=page,
            edit_url=edit_url(book, chapter),
            previous=built[i - 1].info if i else None,
            next=built[i + 1].info if i + 1 < len(built) else None,
        )
        (target / chapter.info.page).write_text(html, encoding="utf-8")
    has_pdf = _copy_pdf(target)
    html = env.get_template("index.html.j2").render(
        **shared, covers=covers, info=None, first=built[0].info, has_pdf=has_pdf
    )
    (target / "index.html").write_text(html, encoding="utf-8")
    html = env.get_template("404.html.j2").render(**shared, info=None)
    (target / "404.html").write_text(html, encoding="utf-8")
    write_licenses(target, HERE / "node_modules")
    book.problems += write_hosting_files(
        target,
        book.config.live_url,
        [chapter.info.page for chapter in built],
        book.config.redirects if len(built) == len(book.chapters) else {},
        book.config.google_verification,
    )
    return {"pages": len(built) + 1, "formulas": len(math), "images": images}


def build_search_index(target: Path) -> None:
    command = [str(HERE / "node_modules/.bin/pagefind"), "--site", str(target)]
    subprocess.run(command, check=True, capture_output=True, text=True)


def _mark_first_image(html: str) -> str:
    """The first image is the chapter's artwork; only later ones load lazily."""
    first, *rest = re.split(r"(?=<img src=\"images/)", html)
    if not rest:
        return html
    lazy = [part.replace("<img ", '<img loading="lazy" ', 1) for part in rest[1:]]
    return "".join([first, rest[0], *lazy])


def _copy_libraries(target: Path) -> None:
    katex = HERE / "node_modules" / "katex" / "dist"
    fonts = target / "static" / "katex" / "fonts"
    fonts.mkdir(parents=True)
    shutil.copy(katex / "katex.min.css", fonts.parent)
    for font in (katex / "fonts").glob("*.woff2"):
        shutil.copy(font, fonts)
    light = HtmlFormatter(style=LightStyle).get_style_defs(".code")
    dark = HtmlFormatter(style=DarkStyle).get_style_defs('[data-theme="dark"] .code')
    (target / "static" / "code.css").write_text(f"{light}\n{dark}\n", encoding="utf-8")


def _copy_pdf(target: Path) -> bool:
    """Offer the PDF for download if it was built before the site."""
    pdf = ROOT / "dist" / "latex" / "cpsat_primer.pdf"
    if pdf.is_file():
        shutil.copy(pdf, target)
    return pdf.is_file()


def _copy_widgets(book: Book, target: Path) -> None:
    users = {
        token.meta["name"]: chapter
        for chapter in book.built
        for token in chapter.tokens
        if token.type == "widget_open"
    }
    source, solver = ROOT / "widgets", ROOT / "wasm" / "prebuilt"
    for problem in copy_widgets(users, source, solver, target / "widgets"):
        book.report(next(iter(users.values())), problem)


def _image_paths(chapter: Chapter) -> list[Path]:
    paths = []
    for token in walk(for_output(chapter.tokens, "web")):
        if token.type in ("image", "image_block"):
            path = local_image(str(token.attrGet("src") or token.meta.get("src", "")))
            if path and path.is_file():
                paths.append(path)
    return paths


def _copy_images(book: Book, target: Path) -> int:
    paths = {path for chapter in book.built for path in _image_paths(chapter)}
    for path in paths:
        destination = target / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, destination)
    icons = target / "static" / "platypus"
    icons.mkdir()
    for callout in CALLOUTS:
        source = ROOT / "images" / f"{callout.icon}_platypus.webp"
        shutil.copy(source, icons / f"{callout.kind}.webp")
    return len(paths)


def _write_covers(book: Book, target: Path) -> dict[str, str]:
    """Small versions of the book cover and the chapters' artwork."""
    folder = target / "static" / "covers"
    folder.mkdir()
    with Image.open(ROOT / "images" / "cover.webp") as image:
        image.thumbnail((1000, 1000))
        image.save(folder / "book.webp", quality=90)
    covers = {}
    for chapter in book.chapters:
        artwork = next(
            (p for p in _image_paths(chapter) if re.search(r"logo_|crashtest", p.name)),
            None,
        )
        if artwork:
            with Image.open(artwork) as image:
                image.thumbnail((560, 560))
                image.convert("RGB").save(
                    folder / f"{chapter.info.id}.webp", quality=80
                )
            covers[chapter.info.id] = f"static/covers/{chapter.info.id}.webp"
    return covers
