"""Tests for the README, website, and LaTeX output of the book generator.

Created in December 2026. A tiny book shows the rules; the last tests check
the real chapters. Nothing here needs Node or LaTeX.
"""

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from book.callouts import CALLOUTS, Callout
from book.config import ROOT, BookConfig, ChapterInfo, load_config
from book.latex import a4_cover, cover_with_date, read_log, write_sources
from book.latex_render import LatexRenderer
from book.model import Book, load_book
from book.parse import for_output
from book.previews import MOVES
from book.readme import convert, render_readme
from book.web import HERE, template_environment
from book.web_render import WebRenderer


def _book(folder: Path, first: str, second: str = '<a name="b"></a>\n\n## B') -> Book:
    """Two built chapters, `a` and `b`, and `c`, which is not built."""
    (folder / "chapters").mkdir()
    texts = {"a": first, "b": second, "c": '<a name="c"></a>\n\n## C'}
    for name, text in texts.items():
        (folder / "chapters" / f"{name}.md").write_text(text, encoding="utf-8")
    chapters = [ChapterInfo(n, n.upper(), "", in_build=n != "c") for n in texts]
    config = BookConfig(
        "Book", "", "", "https://live/", "https://repo", chapters, [], folder
    )
    return load_book(config, folder)


def _web(book: Book, math: dict | None = None) -> str:
    chapter = book.chapters[0]
    renderer = WebRenderer(book, chapter, math or {})
    return renderer.render_page(for_output(chapter.tokens, "web")).body


def _latex(book: Book) -> str:
    chapter = book.chapters[0]
    return LatexRenderer(book, chapter).render(for_output(chapter.tokens, "pdf"))


def test_links_between_chapters(tmp_path: Path):
    """Pages on the web, numbers in the PDF, the live book for the rest."""
    book = _book(tmp_path, "## A\n\n[to b](#b) [to c](#c)")
    web, latex = _web(book), _latex(book)
    assert '<a href="b.html#b">to b</a>' in web
    assert '<a href="https://live/c.html#c">to c</a>' in web
    assert r"\hyperref[web:b]{to b}~\seepage{web:b}" in latex
    assert r"\weblink{https://live/c.html\#c}{to c}" in latex
    assert book.problems == []


def test_dead_links_and_missing_images_are_problems(tmp_path: Path):
    """Both would only be noticed by readers otherwise."""
    url = "https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/no.png"
    book = _book(tmp_path, f"## A\n\n[x](#nowhere)\n\n![x]({url})")
    assert len(book.problems) == 2


def test_duplicate_anchors_are_problems(tmp_path: Path):
    """Links lead to the first one, but may show the number of the second."""
    anchor = '<a name="x"></a>\n\n'
    book = _book(tmp_path, f"## A\n\n{anchor}Text\n\n{anchor}Text", f"{anchor}## B")
    assert book.problems == [
        "chapters/a.md: anchor #x exists 2 times",
        "chapters/b.md: anchor #x also exists in chapters/a.md",
    ]


def test_heading_ids_match_mdbook(tmp_path: Path):
    """Deep links into the current book have to keep working."""
    text = "## A\n\n### Logical Constraints (Propositional Logic)\n\n### X\n\n### X"
    web = _web(_book(tmp_path, text))
    assert 'id="logical-constraints-propositional-logic"' in web
    assert 'id="x"' in web and 'id="x-1"' in web


def test_heading_ids_with_math_match_mdbook(tmp_path: Path):
    """mdBook saw a formula as `\\( ... \\)`, and its spaces became hyphens."""
    web = _web(_book(tmp_path, "## A\n\n### 2.4 One for $3x + 6y \\\\le z$"))
    assert 'id="24-one-for--3x--6y-le-z-"' in web


def test_outputs_do_not_influence_each_other(tmp_path: Path):
    """The PDF once shortened the headings of the pages built after it."""
    text = "## The Long Title\n\n### B\n\n| x |\n| - |\n| 1 |"
    book = _book(tmp_path, text)
    web, latex = _web(book), _latex(book)
    assert '<h1 id="the-long-title">The Long Title' in web
    assert r"\chapter{A}" in latex
    assert (_web(book), _latex(book)) == (web, latex)


def test_code_is_escaped(tmp_path: Path):
    """Special characters in code must be shown, not interpreted."""
    book = _book(tmp_path, "## A\n\n`a_b <c> {d}`\n\n```python\nx < 1\n```")
    assert "<code>a_b &lt;c&gt; {d}</code>" in _web(book)
    latex = _latex(book)
    assert r"\texttt{a\_\allowbreak{}b <c> \{d\}}" in latex
    assert r"\begin{codelisting}" in latex


def test_widget_keeps_its_static_version_everywhere(tmp_path: Path):
    """Only the website gets the interactive part; the PDF links to it."""
    text = "## A\n\n<!-- widget: w -->\n\nStatic\n\n<!-- /widget -->\n\nEnd"
    book = _book(tmp_path, text)
    start = '<div class="widget" id="widget-w" data-widget="w">'
    assert f"{start}\n<p>Static</p>" in _web(book)
    link = r"\webwidget{https://live/a.html\#widget-w}{live/a.html\#widget-w}"
    assert f"Static\n\n{link}" in _latex(book)
    assert convert(text) == "## A\n\nStatic\n\nEnd"


def test_a_widget_twice_in_a_chapter_is_a_problem(tmp_path: Path):
    """The links in the PDF could only lead to the first one."""
    widget = "<!-- widget: w -->\n\n<!-- /widget -->\n\n"
    book = _book(tmp_path, f"## A\n\n{widget}Text\n\n{widget}End")
    assert book.problems == ["chapters/a.md: anchor #widget-w exists 2 times"]


def test_widget_can_have_an_argument(tmp_path: Path):
    """It reaches the widget's code; the part may be empty in the chapter."""
    text = "## A\n\n<!-- widget: w/x -->\n\n<!-- /widget -->\n\nEnd"
    html = _web(_book(tmp_path, text))
    start = '<div class="widget" id="widget-w-x" data-widget="w"'
    assert f'{start} data-argument="x">' in html
    assert convert(text) == "## A\n\nEnd"


@pytest.mark.parametrize("marker", MOVES)
def test_widgets_without_a_static_version_have_a_picture_in_the_pdf(
    tmp_path: Path, marker: str
):
    """A QR code alone would not tell what it leads to."""
    text = f"## A\n\n<!-- widget: {marker} -->\n\n<!-- /widget -->\n\nEnd"
    book = _book(tmp_path, text)
    latex = _latex(book)
    assert latex.index(r"\widgetpreview{images/") < latex.index(r"\webwidget{")
    assert ".pdf" not in _web(book)


def test_tables_in_latex(tmp_path: Path):
    """A small table without hints keeps its natural width."""
    book = _book(tmp_path, "## A\n\n| x | y |\n| - | - |\n| 1 | `2` |")
    assert "x & y \\\\\n\\midrule\n1 & \\texttt{2} \\\\" in _latex(book)


def test_vector_version_of_an_image_is_preferred(tmp_path: Path):
    """The PDF next to a PNG is sharper in print."""
    image = "https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images/inverse.png"
    assert r"\bookimage{images/inverse.pdf}" in _latex(
        _book(tmp_path, f"## A\n\n![x]({image})")
    )


def test_only_own_plots_become_part_of_the_page(tmp_path: Path):
    """Letters of SVGs from PDFs share ids, so on one page they would mix them up."""
    base = "https://raw.githubusercontent.com/d-krupke/cpsat-primer/main/images"
    figure = f"{base}/search_core/fig_uipgraph.svg"
    html = _web(_book(tmp_path, f"## A\n\n![x]({figure})\n\n![y]({base}/pwla.png)"))
    assert 'src="images/search_core/fig_uipgraph.svg"' in html
    assert html.count("<svg") == 1 and 'id="pwla-' in html


def test_unsupported_content_is_reported(tmp_path: Path):
    """Text must never go missing in one output without anyone noticing."""
    book = _book(tmp_path, "## A\n\n<video></video>\n\nText")
    _latex(book)
    _web(book)
    assert any("PDF" in problem for problem in book.problems)
    assert any("HTML in text" in problem for problem in book.problems)


@pytest.mark.parametrize("callout", CALLOUTS, ids=lambda callout: callout.kind)
def test_every_output_knows_every_callout(callout: Callout, tmp_path: Path):
    """A forgotten one would only be noticed in the finished book."""
    book = _book(tmp_path, f"## A\n\n> {callout.markers[0]}\n> Text")
    assert f'<aside class="callout {callout.kind}">' in _web(book)
    assert (ROOT / "images" / f"{callout.icon}_platypus.webp").is_file()
    css = "".join(f.read_text("utf-8") for f in (HERE / "static").glob("*.css"))
    assert css.count(f"--{callout.kind}: #") == 2, "a light and a dark colour"
    assert f"var(--{callout.kind})" in css
    environment = f"platypus{callout.latex}"
    assert f"\\begin{{{environment}}}" in _latex(book)
    manuscript = load_config().pdf_style
    sources = [HERE / "templates" / "book.tex", manuscript / f"{manuscript.name}.tex"]
    defined = "".join(path.read_text("utf-8") for path in sources)
    assert f"\\NewDocumentEnvironment{{{environment}}}" in defined


def test_pdf_without_the_manuscript_chapter(tmp_path: Path):
    """Fonts and callouts come from there, but `trial` may leave it out."""
    config = load_config()
    chapters = [replace(c, in_build=c.id == "intro") for c in config.chapters]
    write_sources(load_book(replace(config, chapters=chapters)), tmp_path)
    preamble = (tmp_path / "manuscript_preamble.tex").read_text(encoding="utf-8")
    assert r"\NewDocumentEnvironment{platypustip}" in preamble
    assert (tmp_path / "images" / "platypus_tip.png").is_file()


def test_no_chapter_shows_its_title_twice():
    """The heading of a part once took the chapter's title; the real one followed."""
    book = load_book(load_config())
    for chapter in book.built:
        for output in ("web", "pdf"):
            tokens = for_output(chapter.tokens, output)
            kinds = [t.type for t in tokens if t.type != "anchors"]
            first = kinds.index("heading_open")
            assert kinds[first + 3] != "heading_open", (chapter.info.id, output)


def test_cover_is_reshaped_from_its_source():
    """The PDF uses the real cover; a changed page size there must be noticed."""
    source = (ROOT / "chapters" / "cover" / "cover.tex").read_text(encoding="utf-8")
    assert "paperwidth=6.3636in,paperheight=9in" in a4_cover(source)
    with pytest.raises(ValueError, match="page size"):
        a4_cover("no geometry")


def test_cover_says_when_the_pdf_was_built():
    """Readers keep the file for years; the date tells them how old theirs is."""
    source = (ROOT / "chapters" / "cover" / "cover.tex").read_text(encoding="utf-8")
    dated = cover_with_date(source, date(2026, 3, 7))
    address = r"\newcommand{\coverURL}{d-krupke.github.io/cpsat-primer"
    assert rf"{address}\\ Version 7 March 2026}}" in dated
    with pytest.raises(ValueError, match="address"):
        cover_with_date("no address", date(2026, 3, 7))


def test_templates_compile():
    """A formatter once broke a condition in one; only a build noticed it."""
    env = template_environment()
    names = env.list_templates(extensions=["j2"])
    assert "chapter.html.j2" in names
    for name in names:
        env.get_template(name)


def test_long_code_can_break(tmp_path: Path):
    """Numbers and paths without spaces would run off the page."""
    book = _book(
        tmp_path,
        "## A\n\n`[12345678901234567]` `PiecewiseLinearFunction`\n\n```\n├ a\n```",
    )
    latex = _latex(book)
    assert r"[1234\allowbreak{}5678\allowbreak{}9012\allowbreak{}" in latex
    assert r"Piecewise\allowbreak{}Linear\allowbreak{}Function" in latex
    assert r"\codesymbol{├} a" in latex


def test_long_tables_can_break(tmp_path: Path):
    """A page-long table in a callout once made LaTeX add pages forever."""
    rows = "\n".join(f"> | {i} | text |" for i in range(20))
    book = _book(tmp_path, f"## A\n\n> [!TIP]\n>\n> | x | y |\n> | - | - |\n{rows}")
    latex = _latex(book)
    assert latex.count(r"\begin{tabular}") == 21
    assert latex.count(r"\par\nopagebreak") == 5  # no lonely row on a page


def test_ordered_lists_keep_their_first_number(tmp_path: Path):
    """Zero is a valid start, too."""
    for start in (0, 1, 3):
        (tmp_path / str(start)).mkdir()
        book = _book(tmp_path / str(start), f"## A\n\n{start}. x")
        assert rf"\begin{{enumerate}}[start={start}]" in _latex(book)


def test_images_from_other_sites(tmp_path: Path):
    """Badges become text; the PDF cannot show a picture it does not have."""
    badge = "[![Open it](https://img.shields.io/x)](https://tool)"
    book = _book(tmp_path, f"## A\n\n{badge} ![comic](https://xkcd/1.png)")
    web, latex = _web(book), _latex(book)
    assert '<a href="https://tool">Open it</a>' in web
    assert '<img src="https://xkcd/1.png" alt="comic">' in web
    assert r"\weblink{https://tool}{Open it} [Image: comic]" in latex


def test_details_are_folded_on_the_web_only(tmp_path: Path):
    """The PDF has to show the content, as nobody can open it there."""
    text = "## A\n\n<details><summary>S</summary>\n\nText\n\n</details>"
    book = _book(tmp_path, text)
    assert "<details><summary>S</summary>\n<p>Text</p>\n</details>" in _web(book)
    assert "\\foldedpart{S}\n\nText" in _latex(book)


def test_latex_log_shows_problems():
    """Missing glyphs and references are only warnings for LaTeX."""
    log = "Missing character: There is no x\nOverfull \\hbox (12.5pt too wide)\n"
    problems, overfull = read_log(log + "LaTeX Warning: Reference `a' undefined\n")
    assert (len(problems), overfull) == (2, 1)


def test_all_chapters_are_consistent():
    """No dead links, duplicate anchors, or missing images in the real book."""
    assert load_book(load_config()).problems == []


def test_config_lists_the_chapters_of_the_live_book():
    """Until the switch, `book.toml` has to follow `.mdbook/SUMMARY.md`."""
    summary = (ROOT / ".mdbook" / "SUMMARY.md").read_text(encoding="utf-8")
    ids = [line.split("./")[1][:-4] for line in summary.splitlines() if "(./" in line]
    assert [chapter.id for chapter in load_config().chapters] == ids


def test_readme_equals_the_current_one():
    """The generator must reproduce the chapters of README.md to the letter."""
    current = (ROOT / "README.md").read_text(encoding="utf-8")
    start = "<!-- This file was generated"
    header, *chapters = render_readme(load_book(load_config())).split(start)
    assert current.startswith(header)
    assert len(chapters) == 17
    current = current.replace("<!-- chapters/", "<!-- ./chapters/")  # one is odd
    assert all(start + chapter in current for chapter in chapters)
