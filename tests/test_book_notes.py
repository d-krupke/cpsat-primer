"""Tests for the explanations in code (`book/notes.py`, `book/api_notes.py`).

Created in December 2026. How they open is tested in `browser/test_notes.py`.
"""

import importlib.util
import re
from html import unescape

import pytest
from ortools.sat.python import cp_model

from book.api_notes import OWNERS, add_api_notes, load_api_notes
from book.config import ROOT, load_config
from book.model import load_book
from book.notes import NoteError, split_notes
from book.parse import ParseError, for_output, parse_markdown
from book.readme import convert
from book.web_render import WebRenderer

CODE = "#: xs: One each.\n#:   Really: **one**.\nxs = max(x)\n"


def _marked(code: str) -> dict[str, str]:
    """The marked parts of the code with their explanations."""
    clean, notes = split_notes(code)
    return {clean[note.start : note.end]: note.text for note in notes}


def _api(code: str) -> list[str]:
    api = {
        "cp_model": {"CpModel": "-"},
        "CpModel": {"add": "-"},
        "Constraint": {"only_enforce_if": "-"},
    }
    return [code[n.start : n.end] for n in add_api_notes(code, [], api)]


def test_notes_belong_to_the_next_line():
    """Several notes, long ones, and indented code all work alike."""
    assert split_notes(CODE)[0] == "xs = max(x)\n"
    assert _marked(CODE) == {"xs": "One each. Really: **one**."}
    code = "x = 1\nif x:\n    #: x + y: Sum.\n    #: z: Name.\n    z = x + y\n"
    assert _marked(code) == {"x + y": "Sum.", "z": "Name."}
    assert split_notes(code)[0] == "x = 1\nif x:\n    z = x + y\n"


def test_whole_names_are_marked():
    """`x` is the variable at the end, not a letter of the other names."""
    clean, [note] = split_notes("#: x: Variable.\nxs = max(x_1, x)")
    assert (note.start, clean[note.start :]) == (14, "x)")


@pytest.mark.parametrize(
    "code",
    [
        "#: y: Not there.\nx = 1",
        "#: x is one.\nx = 1",
        "#: x:\nx = 1",
        "x = 1\n#: x: Below.",
        "#: x = 1: All.\n#: x: Part.\nx = 1",
    ],
)
def test_mistakes_stop_the_build(code: str):
    """Otherwise, notes would vanish or get stale when somebody edits the code."""
    with pytest.raises(NoteError):
        split_notes(code)
    with pytest.raises(ParseError):
        parse_markdown(f"```python\n{code}\n```")


def test_names_of_cp_sat_are_explained_once():
    """Only where they are used as such, not in text or for other objects."""
    assert _api("m = cp_model.CpModel()\nself.model.add(x)\nmodel.add(y)") == [
        "CpModel",
        "add",
    ]
    assert _api("names.add(x)\n# model.add\ns = 'model.add'\nadd(1)") == []
    assert _api("model.address()\nmodel.add(x).only_enforce_if(b)") == [
        "add",
        "only_enforce_if",
    ]


def test_own_notes_come_first():
    """The author knows more about the snippet than the general explanation."""
    clean, notes = split_notes("#: model.add(x): Mine.\nmodel.add(x)")
    assert add_api_notes(clean, notes, {"CpModel": {"add": "General."}}) == notes


def test_api_notes_exist_in_ortools():
    """Names that were misspelled or removed would never be shown."""
    parameters = cp_model.CpSolver().parameters
    owners = {
        "cp_model": cp_model,
        "CpModel": cp_model.CpModel,
        "CpSolver": cp_model.CpSolver,
        "SatParameters": parameters,
        "Constraint": cp_model.Constraint,
    }
    assert owners.keys() == OWNERS.keys()
    for section, texts in load_api_notes().items():
        for name in texts:
            assert hasattr(owners[section], name), f"{section}.{name}"


def test_chapters_show_the_same_code_with_notes():
    """Marks must not change a character, and every mark needs its text."""
    book = load_book(load_config())
    assert book.problems == []
    count = 0
    for chapter in book.built:
        tokens = for_output(chapter.tokens, "web")
        codes = [t.content for t in tokens if t.type == "fence"]
        html = WebRenderer(book, chapter, {}).render_page(tokens).body
        parts = html.split('<div class="listing')[1:]
        shown = [part.split("</pre>")[0] for part in parts]
        text = [unescape(re.sub(r"<[^>]+>", "", s.split(">", 1)[1])) for s in shown]
        # Fences inside of lists come in the same order, but not at the top level.
        assert [t.strip() for t in text] == [c.strip() for c in codes]
        for part in parts:
            marks = part.count('<span class="note">')
            texts = part.partition('class="note-texts"')[2].partition("</div></div>")[0]
            assert texts.count("<div>") == marks
            count += marks
    assert count > 300, "names of CP-SAT are explained"


def test_other_outputs_have_no_notes():
    """The README, also the one of the build script, and the PDF show the code."""
    text = f"```python\n{CODE}```"
    clean = "```python\nxs = max(x)\n```"
    assert convert(text) == clean
    assert parse_markdown(text)[0].content == "xs = max(x)\n"

    script = ROOT / ".scripts" / "build.py"
    spec = importlib.util.spec_from_file_location("old_build", script)
    assert spec and spec.loader
    old_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_build)
    intro = old_build.MarkdownFile("chapters/intro.md", "intro.md")
    assert "#: " in (ROOT / "chapters" / "intro.md").read_text(encoding="utf-8")
    assert "#: " not in intro.content
    assert "xs = [model.new_bool_var" in intro.content
