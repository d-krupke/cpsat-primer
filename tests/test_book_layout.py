"""Tests for numbered figures and `<!-- pdf: ... -->` hints of the book.

Created in December 2026. Both let the chapters stay plain Markdown while the
PDF and the website look like a book; see `book/figures.py` and `book/hints.py`.
"""

from pathlib import Path

import pytest

from book.config import BookConfig, ChapterInfo
from book.latex_render import LatexRenderer
from book.model import Book, load_book
from book.parse import ParseError, for_output, parse_markdown
from book.readme import convert
from book.web_render import WebRenderer

_IMAGE = "![x](https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/inverse.png)"
_FIGURE = f"| {_IMAGE} |\n| :-: |\n| About `a_b` |"
_TABLE = "| x | y |\n| - | - |\n| 1 | 2 |"


def _book(folder: Path, *texts: str) -> Book:
    (folder / "chapters").mkdir()
    names = [f"c{i}" for i in range(1, len(texts) + 1)]
    for name, text in zip(names, texts):
        path = folder / "chapters" / f"{name}.md"
        path.write_text(f"## {name}\n\n{text}", encoding="utf-8")
    chapters = [ChapterInfo(name, name, "", in_build=True) for name in names]
    config = BookConfig(
        "Book", "", "", "https://live/", "https://repo", chapters, [], folder
    )
    return load_book(config, folder)


def _render(book: Book, index: int = 0) -> tuple[str, str]:
    """Website and PDF version of one chapter."""
    chapter = book.chapters[index]
    web = WebRenderer(book, chapter, {})
    page = web.render_page(for_output(chapter.tokens, "web"))
    pdf = LatexRenderer(book, chapter).render(for_output(chapter.tokens, "pdf"))
    return page.body, pdf


def test_picture_with_caption_is_a_numbered_figure(tmp_path: Path):
    """LaTeX counts itself; the website needs the same number in its text."""
    web, pdf = _render(_book(tmp_path, "Text", f"{_FIGURE}\n\n{_FIGURE}"), 1)
    assert "<b>Figure 2.1:</b> About <code>a_b</code></figcaption>" in web
    assert "<b>Figure 2.2:</b>" in web
    assert "<table>" not in web
    assert pdf.count(r"\numberedimage{") == 2
    assert r"About \texttt{a\_\allowbreak{}b}" in pdf


def test_reference_to_a_figure_shows_its_number(tmp_path: Path):
    """Also from another chapter, where "the next figure" would not be enough."""
    link = "See the [plot](#fig-p)."
    figure = f'{link}\n\n<a name="fig-p"></a>\n\n{_FIGURE}'
    book = _book(tmp_path, figure, link)
    assert book.problems == []
    web, pdf = _render(book)
    assert '<a href="#fig-p">plot (Figure&nbsp;1.1)</a>' in web
    assert '<figure class="captioned" id="fig-p">' in web
    assert r"\hyperref[web:fig-p]{plot}~\seepage{web:fig-p}" in pdf
    assert r"\label{web:fig-p}" in pdf
    assert r"\phantomsection" not in pdf  # that would be a link to the section
    assert '<a href="c1.html#fig-p">plot (Figure&nbsp;1.1)</a>' in _render(book, 1)[0]


def test_pictures_in_one_table_are_separate_figures(tmp_path: Path):
    """Side by side or stacked, each has its own caption, number, and anchor."""
    anchors = '<a name="fig-a"></a><a name="fig-b"></a>'
    side = f"| {_IMAGE} | {_IMAGE} |\n| - | - |\n| A | B |"
    stacked = f"| {_IMAGE} |\n| - |\n| C |\n| {_IMAGE} |\n| D |"
    web, pdf = _render(_book(tmp_path, f"{anchors}\n\n{side}\n\n{stacked}"))
    for number, caption in enumerate("ABCD", start=1):
        assert f"<b>Figure 1.{number}:</b> {caption}</figcaption>" in web
    assert web.count('<div class="figures">') == 1
    assert 'id="fig-a"' in web and 'id="fig-b"' in web
    assert pdf.count(r"\numberedimage{") == 4


def test_other_tables_stay_tables(tmp_path: Path):
    """An icon in a normal table must not turn it into figures."""
    text = f"| {_IMAGE} | y |\n| - | - |\n| 1 | 2 |\n\n| Only text |\n| - |\n| 1 |"
    web, _ = _render(_book(tmp_path, text))
    assert web.count("<table>") == 2 and "Figure" not in web


def test_more_anchors_than_figures_is_an_error():
    """The surplus one would point to nothing."""
    with pytest.raises(ParseError, match="anchors"):
        parse_markdown(f'<a name="a"></a><a name="b"></a>\n\n{_FIGURE}')


def test_table_hints(tmp_path: Path):
    """The hint changes the PDF only; the widths are shares of the line."""
    hint = "<!-- pdf: size=tiny, widths=1/3, landscape -->"
    book = _book(tmp_path, f"{hint}\n\n{_TABLE}\n\n{_TABLE}")
    web, pdf = _render(book)
    first, second = pdf.split(r"\end{center}", 1)
    assert r"\begin{landscape}" in first and r"\end{landscape}" in second
    assert r"\tiny" in first and r"{L{0.250}L{0.750}}" in first
    assert r"\tiny" not in second and r"\small" in second
    assert "pdf" not in web


def test_list_and_code_hints(tmp_path: Path):
    """Long listings may be small and use several columns; nested lists count."""
    text = (
        "<!-- pdf: size=tiny, columns=2 -->\n\n- a\n  - b\n- c\n\nText\n\n"
        "<!-- pdf: size=scriptsize -->\n\n```\ncode\n```"
    )
    _, pdf = _render(_book(tmp_path, text))
    start, end = pdf.index(r"\begin{multicols}{2}"), pdf.index(r"\end{multicols}")
    assert start < pdf.index("} a") < end < pdf.index("Text")
    assert pdf[start:end].count(r"\end{itemize}") == 2
    assert r"fontsize=\scriptsize" in pdf


@pytest.mark.parametrize(
    ("hint", "block", "message"),
    [
        ("szie=tiny", _TABLE, "szie"),
        ("size=mini", _TABLE, "mini"),
        ("columns=two", "- a", "two"),
        ("widths=1/2/3", _TABLE, "2 columns"),
        ("columns=2", _TABLE, "columns"),
        ("size=tiny", "Just text", "table, list, or code"),
        ("size=tiny", "", "table, list, or code"),
    ],
)
def test_wrong_hints_stop_the_build(hint: str, block: str, message: str):
    """A typo would otherwise just do nothing, and nobody would know why."""
    with pytest.raises(ParseError, match=message):
        parse_markdown(f"<!-- pdf: {hint} -->\n\n{block}")


def test_readme_keeps_hints_as_comments():
    """GitHub does not show them, and the current build keeps them as well."""
    text = f"<!-- pdf: size=tiny -->\n\n{_TABLE}"
    assert convert(text) == text
