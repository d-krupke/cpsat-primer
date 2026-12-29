"""Tests for the explanations in code (`book/notes.py`, `book/hovers.py`, ...).

Created in December 2026. How they open is tested in `browser/test_notes.py`.
"""

import importlib.util
import re
from html import unescape

import pytest
from ortools.sat.python import cp_model

from book.api_notes import OWNERS, find_api_names, load_api_notes
from book.config import ROOT, load_config
from book.full_code import FullCodes
from book.hovers import Hovers
from book.model import load_book, plain_text
from book.notes import Note, NoteError, split_notes
from book.parse import ParseError, for_output, parse_markdown
from book.readme import convert
from book.signatures import read_hover, simplify_type
from book.snippets import Snippet
from book.ty_server import TypeServer
from book.web_render import WebRenderer

CODE = "#: One each.\n#: Really: **one**.\nxs = max(x)\n"


def _api(code: str) -> list[str]:
    api = {
        "cp_model": {"CpModel": "-"},
        "CpModel": {"add": "-"},
        "Constraint": {"only_enforce_if": "-"},
    }
    return [name for _, name in find_api_names(code, api).values()]


def _cards(code: str, *before: Snippet, earlier: str = "") -> dict[str, str]:
    """All cards of a snippet: the first line and the description."""
    [fence] = parse_markdown(f"```python\n{code}\n```")
    index = {snippet.id: snippet for snippet in before}
    with TypeServer() as server:
        codes = FullCodes(index)
        codes.add(earlier)
        full = codes.add(fence.content)
        Hovers(server, load_api_notes()).add_cards(fence, full)
    cards = [child for child in fence.children or [] if child.type == "card"]
    for card in cards:  # every place shows the name that the card is about
        name = re.sub(r"^class |\W.*", "", card.content.split("\n")[0])
        assert {fence.content[a:b] for a, b in card.meta["places"]} == {name}
    return {card.content.split("\n")[0]: plain_text(card) for card in cards}


def test_notes_belong_to_the_next_line():
    """Several lines are one text, and indented code works alike."""
    assert split_notes(CODE) == (
        "xs = max(x)\n",
        [Note(0, "One each. Really: **one**.")],
    )
    code = "x = 1\nif x:\n    #: Sum.\n    z = x\n"
    assert split_notes(code) == ("x = 1\nif x:\n    z = x\n", [Note(2, "Sum.")])


@pytest.mark.parametrize("code", ["#:\nx = 1", "x = 1\n#: Below.", "#: Gap.\n\nx = 1"])
def test_mistakes_stop_the_build(code: str):
    """Otherwise, notes would vanish or end up at an empty line."""
    with pytest.raises(NoteError):
        split_notes(code)
    with pytest.raises(ParseError):
        parse_markdown(f"```python\n{code}\n```")


def test_names_of_cp_sat_are_found():
    """Only where they are used as such, not in text or for other objects."""
    code = "m = cp_model.CpModel()\nself.model.add(x)\nmodel.add(y)"
    assert _api(code) == ["CpModel", "add", "add"]
    assert _api("names.add(x)\n# model.add\ns = 'model.add'\nadd(1)") == []
    assert _api("model.address()\nmodel.add(x).only_enforce_if(b)") == [
        "add",
        "only_enforce_if",
    ]


@pytest.mark.parametrize(
    ("full", "short"),
    [
        ("Literal[2000]", "int"),
        ("Literal[1, 2]", "int"),
        ("LinearExpr | Literal[0]", "LinearExpr"),
        # NumPy's numbers, up to version 2.5 and since 2.6
        ("float | signedinteger[_8Bit] | ... omitted 5 union elements", "float"),
        ("float | int8 | uint64 | float64", "float"),
        ("int | signedinteger[_8Bit] | ... omitted 5 union elements", "int"),
        ("list[tuple[int | Unknown, IntVar]]", "list[tuple[int, IntVar]]"),
        ("dict[str, Unknown]", "dict[str, ...]"),
        ("dict[Unknown, Unknown]", "dict"),
        ("Unknown & ~None", ""),
        ("Unknown | None", ""),
        ("cp_model.CpModel | None", "CpModel | None"),
        ("Literal[Color.RED]", "Color"),
        ("<module 'math'>", ""),
    ],
)
def test_types_are_short(full: str, short: str):
    """Readers should see what matters, and nothing if ty does not know it."""
    assert simplify_type(full) == short


def test_signatures_are_readable():
    """Long ones have a line for each argument, and overloads one after another."""
    hover = "bound method CpModel.maximize(obj: LinearExpr | float) -> Unknown"
    signature = read_hover("maximize", hover + "\n" + "-" * 45 + "\nSets it.\n\nMore.")
    assert signature
    assert signature.text == "maximize(obj: LinearExpr | float)"
    assert (signature.owner, signature.doc) == ("CpModel", "Sets it.")
    long = read_hover("f", f"def f(a: dict[str, int], {'b' * 50}: int = 1) -> None")
    assert long and long.text == (
        f"f(\n    a: dict[str, int],\n    {'b' * 50}: int = 1,\n) -> None"
    )
    both = read_hover("f", "def f(a: int) -> int\ndef f(a: str) -> str")
    assert both and both.text == "f(a: int) -> int\nf(a: str) -> str"


def test_names_show_types_and_arguments():
    """What an editor shows, and the author's note wherever the variable is used."""
    cards = _cards(
        "model = cp_model.CpModel()\n"
        "#: One per **item**.\n"
        "xs = [model.new_bool_var(f'x_{i}') for i in range(3)]\n"
        "model.maximize(sum(xs))"
    )
    assert cards["xs: list[IntVar]"] == "One per item."
    assert cards["maximize(obj: LinearExpr | float)"].startswith("Asks for")
    assert cards["model: CpModel"]
    assert cards["i: int"] == ""
    assert not any(name.startswith(("range", "sum")) for name in cards)


def test_fragments_use_the_context_of_their_marker():
    """Without it, unknown names have no card, but names of CP-SAT still do."""
    code = "model.add(y <= 5)"
    assert list(_cards(code)) == [
        "add(ct: BoundedLinearExpression | bool) -> Constraint"
    ]
    setup = "model = cp_model.CpModel()\ny = model.new_int_var(0, 9, 'y')\n"
    snippet = Snippet("a/b", code, ROOT / "a.md", 1, setup=setup)
    assert "y: IntVar" in _cards(code, snippet)
    assert _cards("this is no ... code") == {}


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
    api = load_api_notes()
    assert api.pop("types").keys() <= {*dir(cp_model), "Literal"}
    assert api.keys() == owners.keys()
    for section, texts in api.items():
        for name in texts:
            assert hasattr(owners[section], name), f"{section}.{name}"


def test_chapters_show_the_same_code_with_notes():
    """Marks must not change a character, and every mark needs its text."""
    book = load_book(load_config(), hovers=True)
    assert book.problems == []
    assert book.cards > 1000, "ty finds the types"
    for chapter in book.built:
        tokens = for_output(chapter.tokens, "web")
        codes = [t.content for t in tokens if t.type == "fence"]
        html = WebRenderer(book, chapter, {}).render_page(tokens).body
        parts = html.split('<div class="listing')[1:]
        shown = [part.split("</pre>")[0].split("<pre")[-1] for part in parts]
        text = [unescape(re.sub(r"<[^>]+>", "", s.split(">", 1)[1])) for s in shown]
        # Fences inside of lists come in the same order, but not at the top level.
        assert [t.strip() for t in text] == [c.strip() for c in codes]
        for part in parts:
            used = {int(number) for number in re.findall(r'data-note="(\d+)"', part)}
            texts = part.partition('class="note-texts"')[2]
            count = len(re.findall(r'<div><div class="(?:code|text)">', texts))
            assert used == set(range(count))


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


def test_types_come_from_earlier_blocks():
    """Most blocks are only a part, and the variables are created before it."""
    earlier = "m = cp_model.CpModel()\nxs = {n: m.new_bool_var(n) for n in 'ab'}\n"
    cards = _cards("total = sum(xs.values())", earlier=earlier)
    assert "xs: dict[str, IntVar]" in cards


def test_the_known_half_of_a_dict_is_shown():
    code = "m = cp_model.CpModel()\nxs = {n: m.new_bool_var('') for n in unknown}\n"
    assert "xs: dict[..., IntVar]" in _cards(code)
