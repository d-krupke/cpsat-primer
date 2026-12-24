"""Writes the LaTeX edition and compiles it to a PDF.

Created in December 2026 for the book generator. Markdown chapters are
converted; a chapter with a LaTeX manuscript is included from its own sources,
so nothing is lost on a detour through Markdown.
"""

import re
import subprocess
from datetime import date
from pathlib import Path

from pygments.formatters.latex import LatexFormatter

from .config import ROOT, ChapterInfo
from .highlight import LightStyle
from .latex_render import LatexRenderer
from .latex_text import escape_tex, label
from .model import Book, Chapter
from .parse import for_output
from .pdf_images import write_image

HERE = Path(__file__).parent
_PREAMBLE_START = "% --- Tables, lists, floats"
_PREAMBLE_END = "\\setlist[itemize]"


class LatexError(RuntimeError):
    """LaTeX stopped; the message is the relevant part of its log."""


def _between(text: str, start: str, end: str) -> str:
    """The part from `start` up to `end`; both have to exist exactly once."""
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"cannot find the part from {start!r} to {end!r}")
    return text[text.index(start) : text.index(end)]


def _read_manuscript(manuscript: Path) -> tuple[str, str]:
    """Its main file, and its folder as seen from `dist/latex/`."""
    source = (manuscript / f"{manuscript.name}.tex").read_text(encoding="utf-8")
    return source, f"../../{manuscript.relative_to(ROOT)}"


def manuscript_preamble(source: str, folder: str) -> str:
    """The packages and macros of a manuscript, usable from another folder."""
    preamble = _between(source, _PREAMBLE_START, _PREAMBLE_END)
    preamble = preamble.replace(r"\input{", rf"\input{{{folder}/")
    preamble = preamble.replace(r"\addbibresource{", rf"\addbibresource{{{folder}/")
    # Our copy of the icons also contains the video platypus.
    return preamble.replace(
        r"\newcommand{\platypusassets}{figures}",
        r"\newcommand{\platypusassets}{images}",
    )


def manuscript_chapter(info: ChapterInfo, source: str, folder: str, anchor: str) -> str:
    """A manuscript as one chapter: its abstract, sections, and references."""
    abstract = _between(source, r"\begin{abstract}", r"\end{abstract}")
    abstract = abstract.removeprefix(r"\begin{abstract}").replace(r"\noindent", "", 1)
    inputs = re.findall(r"^\\input\{(sections/[^}]+)\}", source, re.MULTILINE)
    if not inputs:
        raise ValueError(f"no sections in the manuscript of {info.id}")
    lines = [rf"\chapter{{{escape_tex(info.title)}}}\label{{{label(anchor)}}}"]
    lines += [abstract.strip(), ""]
    lines += [rf"\input{{{folder}/{path}}}" for path in inputs]
    lines.append(r"\printbibliography[heading=subbibintoc,title={References}]")
    return "\n".join(lines) + "\n"


def write_sources(book: Book, target: Path) -> int:
    """Write everything xelatex needs and return the number of images."""
    style = book.config.pdf_style
    images = {icon: icon.name for icon in (style / "figures").glob("platypus_*.png")}
    body = []
    part = None
    for chapter in book.built:
        if chapter.info.part != part:
            part = chapter.info.part
            body.append(rf"\part{{{escape_tex(part or '')}}}")
        if chapter.info.manuscript:
            source, folder = _read_manuscript(chapter.info.manuscript)
            anchor = _first_anchor(chapter)
            text = manuscript_chapter(chapter.info, source, folder, anchor)
        else:
            renderer = LatexRenderer(book, chapter)
            text = renderer.render(for_output(chapter.tokens, "pdf"))
            for path, name in renderer.images.items():
                if name in images.values() and path not in images:
                    raise ValueError(f"two images would be called {name} in the PDF")
                images[path] = name
        (target / f"{chapter.info.id}.tex").write_text(text, encoding="utf-8")
        body.append(rf"\input{{{chapter.info.id}.tex}}")
    images[ROOT / "images" / "tv_platypus.webp"] = "platypus_video.png"
    folder = target / "images"
    folder.mkdir(exist_ok=True)
    for path, name in images.items():
        write_image(path, folder / name)

    source, folder = _read_manuscript(style)
    preamble = manuscript_preamble(source, folder)
    frame = (HERE / "templates" / "book.tex").read_text(encoding="utf-8")
    values = {
        "title": escape_tex(book.config.title),
        "author": escape_tex(book.config.author),
        "manuscript": folder,
        "pygments": LatexFormatter(style=LightStyle).get_style_defs(),
        "body": "\n".join(body),
    }
    for key, value in values.items():
        frame = frame.replace(f"<< {key} >>", value)
    (target / "manuscript_preamble.tex").write_text(preamble, encoding="utf-8")
    (target / "cpsat_primer.tex").write_text(frame, encoding="utf-8")
    return len(images)


def a4_cover(source: str) -> str:
    """The 6x9in cover on a page shaped like A4.

    Everything on it is placed relative to the page's edges, so a slightly wider
    page needs no other change; stretching or padding the cover would show.
    """
    size = "paperwidth=6in,paperheight=9in"
    if size not in source:
        raise ValueError(f"cover.tex no longer has the page size {size}")
    return source.replace(size, f"paperwidth={9 * 210 / 297:.4f}in,paperheight=9in")


def cover_with_art(source: str, art: str) -> str:
    """The cover with another file as its art."""
    before = r"\newcommand{\coverArt}{jetpack_platypus.png}"
    if before not in source:
        raise ValueError("cover.tex no longer names its cover art as expected")
    return source.replace(before, rf"\newcommand{{\coverArt}}{{{art}}}")


def cover_with_date(source: str, built: date) -> str:
    """The cover with the day of the build below the address of the website."""
    address = re.compile(r"(\\newcommand\{\\coverURL\}\{[^{}]+)\}")
    if not address.search(source):
        raise ValueError("cover.tex no longer names the website's address as expected")
    day = f"{built.day} {built:%B %Y}"
    return address.sub(lambda m: rf"{m[1]}\\ Built on {day}}}", source, count=1)


def write_cover(target: Path, built: date) -> None:
    """The cover for the PDF; the original stays as it is for the other outputs."""
    folder = ROOT / "chapters" / "cover"
    source = (folder / "cover.tex").read_text(encoding="utf-8")
    art = "jetpack_platypus.jpg"
    text = cover_with_date(cover_with_art(a4_cover(source), art), built)
    (target / "cover.tex").write_text(text, encoding="utf-8")
    write_image(folder / "jetpack_platypus.png", target / art)


def _run_latex(name: str, folder: Path) -> str:
    """Compile a file and return its log."""
    command = ["latexmk", "-xelatex", "-interaction=nonstopmode", "-halt-on-error"]
    done = subprocess.run(
        [*command, name], cwd=folder, capture_output=True, text=True, errors="replace"
    )
    path = (folder / name).with_suffix(".log")
    log = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    if done.returncode:
        for suffix in (".aux", ".bcf", ".toc", ".fdb_latexmk"):  # may be cut off
            path.with_suffix(suffix).unlink(missing_ok=True)
        error = re.search(r"^!.*?^l\.\d+.*?$", log, re.MULTILINE | re.DOTALL)
        raise LatexError(error[0] if error else done.stdout[-2000:])
    return log


def build_pdf(book: Book, target: Path) -> dict[str, int]:
    """Compile the PDF. LaTeX's own files stay, which makes the next run faster."""
    target.mkdir(parents=True, exist_ok=True)
    images = write_sources(book, target)
    write_cover(target, date.today())
    _run_latex("cover.tex", target)
    log = _run_latex("cpsat_primer.tex", target)
    problems, overfull = read_log(log)
    book.problems += [f"pdf: {problem}" for problem in problems]
    pages = re.search(r"Output written on .*?\((\d+) pages", log.replace("\n", " "))
    return {
        "pages": int(pages[1]) if pages else 0,
        "images": images,
        "lines more than 5 pt too wide": overfull,
    }


def read_log(log: str) -> tuple[list[str], int]:
    """Problems a reader would see, and the number of clearly too wide lines."""
    problems = re.findall(r"Missing character: .*", log)
    problems += re.findall(r"LaTeX Warning: (?:Reference|Citation) .*", log)
    widths = re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)
    return sorted(set(problems)), sum(float(width) > 5 for width in widths)


def _first_anchor(chapter: Chapter) -> str:
    heading = next(t for t in chapter.tokens if t.type == "heading_open")
    return heading.meta["anchors"][0]
