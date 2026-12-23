"""Cards that open when a reader points at a name in Python code, as in an editor.

Created in December 2026 for the website. A card shows the type or the signature,
which the type checker ty finds out, and below it a description from

1. `api_notes.toml` for names of CP-SAT,
2. the author's note on the line that defines the variable,
3. the documentation of a function in the snippet, or `types` in `api_notes.toml`.

Many snippets are fragments. The hidden setup and the required snippets of their
`snippet:` marker are the context in which ty looks at them. Names that stay
unknown get no card, so nothing has to be done for a fragment without a marker.
"""

import ast
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from markdown_it.token import Token

from .api_notes import OWNERS, ApiNotes, find_api_names
from .notes import strip_notes
from .parse import parse_inline
from .signatures import Signature, read_hover, simplify_type
from .snippets import Snippet, execution_order
from .ty_server import TypeServer

_IMPORT = "from ortools.sat.python import cp_model\n"


@dataclass(frozen=True)
class _Name:
    text: str
    line: int
    column: int  # in bytes, like `ast`
    annotation: str = ""


class Hovers:
    """Finds the cards for one snippet after the other."""

    def __init__(self, server: TypeServer, api: ApiNotes, index: dict[str, Snippet]):
        self._server = server
        self._api = api
        self._index = index
        self._by_code = {_key(s.code): s for s in index.values()}
        self._signatures = self._api_signatures()

    def add_cards(self, fence: Token, *, explain_api: bool = True) -> int:
        """Append `card` tokens to the children of the fence; returns how many.

        `meta["places"]` are the ranges in the code that open the card. A card
        with `meta["main"]` explains CP-SAT; its first place should stand out.
        """
        api = find_api_names(fence.content, self._api) if explain_api else {}
        places: dict[tuple[str, str, bool], list[tuple[int, int]]] = {}
        for start, (section, name) in api.items():
            signature = self._signatures[section, name]
            card = (signature, self._api[section][name], True)
            places.setdefault(card, []).append((start, start + len(name)))
        notes = {n.meta["line"]: n.content for n in fence.children or []}
        for start, name, signature, text in self._typed_names(fence.content, notes):
            if start not in api:
                card = (signature, text, False)
                places.setdefault(card, []).append((start, start + len(name)))
        cards = [
            Token(
                "card",
                "",
                0,
                content=signature,
                children=parse_inline(text) if text else [],
                meta={"places": ranges, "main": main},
            )
            for (signature, text, main), ranges in places.items()
        ]
        fence.children = [*(fence.children or []), *cards]
        return len(cards)

    def _api_signatures(self) -> dict[tuple[str, str], str]:
        keys = [(s, name) for s in OWNERS for name in self._api.get(s, {})]
        lines = [f"{OWNERS[section].example}.{name}" for section, name in keys]
        places = [
            (number, len(line) - len(name))
            for number, (line, (_, name)) in enumerate(zip(lines, keys), start=2)
        ]
        answers = self._server.hover(_IMPORT + "\n".join(lines), places)
        found = {}
        for key, answer in zip(keys, answers):
            signature = read_hover(key[1], answer)
            found[key] = signature.text if signature else key[1]
        return found

    def _typed_names(
        self, code: str, notes: dict[int, str]
    ) -> Iterator[tuple[int, str, str, str]]:
        """Position, name, signature, and description."""
        try:
            tree = ast.parse(code)
        except SyntaxError:  # e.g. a fragment with placeholders
            return
        context = self._context(code)
        names = list(_names(tree))
        first = context.count("\n")
        answers = self._server.hover(
            context + code, [(name.line + first, name.column) for name in names]
        )
        own = _definitions(context + code)
        described = _described_variables(tree, notes)
        lines = code.splitlines(keepends=True)
        for name, answer in zip(names, answers):
            signature = read_hover(name.text, answer)
            if kind := simplify_type(name.annotation) if name.annotation else "":
                signature = Signature(f"{name.text}: {kind}", type=kind)
            text = described.get(name.text, "")
            if signature and signature.callable:
                if name.text not in own and signature.owner not in self._api["types"]:
                    continue  # Python itself and other packages
                text = _without_links(signature.doc)
            elif signature:
                text = text or self._describe_type(signature.type)
            if signature or text:
                line = lines[name.line - 1].encode()[: name.column].decode()
                start = sum(map(len, lines[: name.line - 1])) + len(line)
                yield start, name.text, signature.text if signature else name.text, text

    def _context(self, code: str) -> str:
        """What runs before the snippet, without the snippet itself."""
        snippet = self._by_code.get(_key(code))
        parts = [_IMPORT]
        for part in execution_order(self._index, snippet.id) if snippet else []:
            parts += [part.setup, part.code if part is not snippet else ""]
        return "".join(f"{part.rstrip()}\n" for part in parts if part)

    def _describe_type(self, kind: str) -> str:
        known = (self._api["types"].get(word) for word in re.findall(r"\w+", kind))
        return next(filter(None, known), "")


def _key(code: str) -> str:
    return strip_notes(code).strip()


def _without_links(text: str) -> str:
    """Links of a docstring lead nowhere in the book."""
    return re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)


def _names(tree: ast.AST) -> Iterator[_Name]:
    """All variables, arguments, and attributes that are used in the code."""
    annotated = {
        id(node.target): ast.unparse(node.annotation)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
    }
    for node in ast.walk(tree):
        note = annotated.get(id(node), "")
        if isinstance(node, ast.Name):
            name = _Name(node.id, node.lineno, node.col_offset, note)
        elif isinstance(node, ast.arg):
            note = ast.unparse(node.annotation) if node.annotation else ""
            name = _Name(node.arg, node.lineno, node.col_offset, note)
        elif isinstance(node, ast.Attribute):
            assert node.end_lineno and node.end_col_offset
            column = node.end_col_offset - len(node.attr.encode())
            name = _Name(node.attr, node.end_lineno, column, note)
        else:
            continue
        if name.text not in ("self", "cls", "_"):
            yield name


def _definitions(code: str) -> set[str]:
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    return {node.name for node in ast.walk(ast.parse(code)) if isinstance(node, kinds)}


def _described_variables(tree: ast.AST, notes: dict[int, str]) -> dict[str, str]:
    """Variables that are defined on a line with a note."""
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        targets: Iterable[ast.expr] = ()
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.lineno - 1 in notes:
                found.setdefault(target.id, notes[target.lineno - 1])
    return found
