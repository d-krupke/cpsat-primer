"""The complete program behind every code block, see `book/full_code.py`.

Created in December 2026. First what is put in front of a block, then all blocks of
the book: what the website shows as "full code" has to run.
"""

import ast
import os
import subprocess
import sys
from functools import cache
from importlib.util import find_spec

import pytest

from book.config import load_config
from book.full_code import EXTERNAL, FullCode, FullCodes
from book.model import load_book, python_blocks
from book.snippets import Snippet

IMPORT = "from ortools.sat.python import cp_model"


def _last(*blocks: str, index: dict[str, Snippet] | None = None) -> FullCode:
    """The full code of the last block of a chapter."""
    codes = FullCodes(index or {})
    return [codes.add(block) for block in blocks][-1]


def test_nothing_is_added_to_a_block_that_has_everything():
    full = _last("x = 1\n", "y = 2\nprint(y)\n")
    assert full.is_complete and not full.parts and not full.is_worth_showing


def test_missing_names_come_from_earlier_blocks_and_what_those_need():
    full = _last("a = 1\n", "unrelated = 0\n", "b = a + 1\n", "print(b)\n")
    assert full.parts == ("a = 1", "b = a + 1")
    assert full.is_worth_showing


def test_the_nearest_definition_counts():
    assert _last("a = 1\n", "a = 2\n", "print(a)\n").parts == ("a = 2",)


def test_names_inside_of_functions_are_not_available_later():
    full = _last("def f():\n    inner = 1\n", "print(inner)\n")
    assert full.missing == {"inner"} and not full.is_worth_showing


def test_of_an_earlier_import_only_the_import_is_taken():
    """Otherwise half of the chapter would come along with `datetime`."""
    full = _last("from datetime import date\nlong = 1\n", "print(date)\n")
    assert full.parts == ("from datetime import date",)


def test_cp_model_is_imported_but_that_alone_is_not_worth_showing():
    full = _last("model = cp_model.CpModel()\n")
    assert full.parts == (IMPORT,) and full.is_complete
    assert not full.is_worth_showing


def test_imports_of_the_books_own_files_are_replaced_by_their_blocks():
    """Spaces remain, because notes and cards refer to lines and characters."""
    code = "from .shapes import (\n    Box,\n)\nprint(Box)\n"
    full = _last("class Box: ...\n", code)
    assert full.parts == ("class Box: ...",)
    assert full.dropped == (0, 1, 2)
    assert full.code.split() == ["print(Box)"]
    assert full.code.index("print") == code.index("print")


def test_imports_of_own_files_that_the_chapter_does_not_show_are_missing():
    full = _last("from .shapes import Box\nprint(Box)\n")
    assert full.missing == {"Box"} and not full.dropped


def test_fragments_with_placeholders_have_no_full_code():
    assert not _last("model.add(...\n").is_complete


@cache
def _book() -> dict[str, tuple[str, FullCode]]:
    """Chapter and full code by `chapter-number of the block`."""
    return {
        f"{chapter.info.id}-{number}": (chapter.info.id, token.meta["full"])
        for chapter in load_book(load_config()).built
        for number, token in enumerate(python_blocks(chapter), 1)
    }


def _runnable() -> list[str]:
    return [name for name, (_, full) in _book().items() if full.is_complete]


def test_most_blocks_have_a_full_code():
    """Notices when a change in a chapter breaks the chain for many blocks."""
    assert len(_runnable()) >= 0.85 * len(_book())


@pytest.mark.parametrize("name", _runnable())
def test_full_code_runs(name: str, tmp_path):
    _, full = _book()[name]
    needed = {
        (node.module or "") if isinstance(node, ast.ImportFrom) else node.names[0].name
        for node in ast.walk(ast.parse(full.text))
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    for package in sorted({module.split(".")[0] for module in needed} & EXTERNAL):
        if find_spec(package) is None:
            pytest.skip(f"needs {package}")
    result = subprocess.run(
        [sys.executable, "-c", full.text],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "MPLBACKEND": "agg"},
    )
    assert result.returncode == 0, result.stderr


def test_arguments_have_type_hints():
    """Without them, the cards on the website could not tell what is passed."""
    untyped = []
    for chapter in load_book(load_config()).built:
        for token in python_blocks(chapter):
            try:
                tree = ast.parse(token.content)
            except SyntaxError:  # a fragment with placeholders
                continue
            untyped += [
                f"{chapter.info.path}: {node.name}({arg.arg})"
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                for arg in [*node.args.args, *node.args.kwonlyargs]
                if arg.annotation is None and arg.arg not in ("self", "cls")
            ]
    assert untyped == []
