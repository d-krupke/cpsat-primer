"""Tests for the Markdown dialect of the book generator (`book/parse.py`).

Created in December 2026. Each test uses the smallest text that shows one rule.
"""

import pytest

from book.parse import ParseError, for_output, parse_markdown


def _types(text: str, output: str | None = None) -> list[str]:
    tokens = parse_markdown(text)
    return [t.type for t in (for_output(tokens, output) if output else tokens)]


def _text(text: str, output: str) -> str:
    tokens = for_output(parse_markdown(text), output)
    return " ".join(t.content for t in tokens if t.type == "inline")


def _formula(text: str, **options) -> str:
    inline = parse_markdown(text, **options)[1]
    return next(t.content for t in inline.children or [] if t.type == "math_inline")


def test_anchor_belongs_to_the_following_heading():
    """Both anchors must reach the heading, otherwise links miss its number."""
    heading = parse_markdown('<a name="a"></a> <a name="b"></a>\n\n## Title')[0]
    assert (heading.type, heading.meta["anchors"]) == ("heading_open", ["a", "b"])


def test_anchor_without_heading_is_kept():
    """Figures have anchors, too; these stay where they are."""
    token = parse_markdown('<a name="fig"></a>\n\nText')[0]
    assert (token.type, token.meta["anchors"]) == ("anchors", ["fig"])


@pytest.mark.parametrize(
    ("marker", "kind"),
    [("[!TIP]", "tip"), (":reference:", "book"), (":video:", "video")],
)
def test_callout_spellings(marker: str, kind: str):
    """Text after a blank line, on the next line, or right after the marker: the
    chapters use all three, and the marker itself must not be shown."""
    for separator in ("\n>\n> ", "\n> ", " "):
        text = f"> {marker}{separator}Hello"
        token = parse_markdown(text)[0]
        assert (token.type, token.meta["kind"]) == ("callout_open", kind)
        assert _text(text, "web") == "Hello"


def test_unknown_callout_is_an_error():
    """A typo would otherwise be printed as text."""
    with pytest.raises(ParseError, match=":vidoe:"):
        parse_markdown("> :vidoe: Hello")


def test_callout_title_comes_from_a_bold_first_line():
    """The search core chapter gives its callouts their own titles."""
    token = parse_markdown("> [!NOTE]\n> **My title**\n>\n> Hello")[0]
    assert token.meta["title"] == "My title"


def test_plain_quote_inside_a_callout_does_not_close_it():
    """Only the outer quote is the callout."""
    types = _types("> [!TIP]\n>\n> A\n>\n> > B\n>\n> C")
    assert types.index("blockquote_close") < types.index("callout_close")
    assert types.count("callout_close") == 1


def test_text_can_be_limited_to_outputs():
    """The old README markers and the new `only` markers do the same."""
    old = "<!-- START_SKIP_FOR_README -->\n\nA\n\n<!-- STOP_SKIP_FOR_README -->\n\nB"
    new = "<!-- only: web, pdf -->\n\nA\n\n<!-- /only -->\n\nB"
    for text in (old, new):
        assert _text(text, "web") == "A B"
        assert _text(text, "readme") == "B"


def test_snippet_comments_disappear():
    """Hidden test setup, also over several lines, must not be published."""
    assert _types("<!-- snippet: a/b\nx = 1\n-->\n\n```python\ny = x\n```") == ["fence"]


@pytest.mark.parametrize(
    "text",
    [
        "<!-- widget: a -->\n\nText",
        "<!-- /widget -->",
        "<!-- only: web -->\n\n<!-- only: pdf -->\n\n<!-- /only -->",
        "<!-- only: website -->\n\nText\n\n<!-- /only -->",
    ],
)
def test_wrong_markers_are_errors(text: str):
    """A forgotten or misspelled marker could silently hide half a chapter."""
    with pytest.raises(ParseError):
        parse_markdown(text)


def test_details_keep_their_content():
    """The content is normal Markdown, so all outputs can render it."""
    for start in (
        "<details><summary>More</summary>",
        "<details>\n<summary>\nMore\n</summary>",
    ):
        tokens = parse_markdown(f"{start}\n\n- a\n</details>")
        assert tokens[0].meta == {"summary": "More"}
        assert [tokens[1].type, tokens[-1].type] == [
            "bullet_list_open",
            "details_close",
        ]


def test_centered_image_with_link_and_caption():
    """Markdown cannot center or resize, so the chapters use HTML for this."""
    html = '<p align="center">\n<a href="u"><img src="s" alt="A"></a>\n<br>\n<em>Go</em>\n</p>'
    token = parse_markdown(html)[0]
    assert token.type == "image_block"
    assert [token.meta[k] for k in ("src", "href", "caption")] == ["s", "u", "Go"]


def test_math_is_plain_tex():
    """GitHub needs extra backslashes, KaTeX and LaTeX must not see them."""
    assert _formula(r"$\\{1, 2\\}$") == r"\{1, 2\}"
    assert _formula(r"$\[ 1, 2 \]$") == "[ 1, 2 ]"
    assert _formula(r"$x \\le 3$", doubled_backslashes=True) == r"x \le 3"
