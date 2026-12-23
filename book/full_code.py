"""The complete program behind each code block of a chapter.

Created in December 2026. Blocks show only what matters at that point and rely on
earlier ones, on imports, or on what the text says. Three things need all of it:
the website unfolds it for readers, `hovers` looks up types in it, and
`tests/test_full_code.py` runs it. What is put in front of a block:

1. What its `snippet:` marker says, see `snippets.py`: hidden setup and `requires`.
2. For names that are still missing, the nearest earlier block that defines them,
   with all that this one needs. No marker is necessary for that. If the name is
   only imported there, the import is enough.
3. The import of `cp_model`, which the chapters assume.

Some chapters spread a package over their blocks: `from .data_schema import Shift`
refers to an earlier block. Such imports are dropped, as their names are there.
All other packages have to be installed or in `EXTERNAL`.
If names stay unknown (`missing`), the block is a sketch and has no full code; to
change that, give it a marker with some setup.
"""

import ast
import builtins
from dataclasses import dataclass
from importlib.util import find_spec

from .notes import strip_notes
from .snippets import Snippet, execution_order

_IMPORT = "from ortools.sat.python import cp_model"
_KNOWN = {*dir(builtins), "__file__", "__name__"}
# Packages that the chapters use but the book does not need to have installed
EXTERNAL = {
    "cpsat_utils",
    "fastapi",
    "httpx",
    "hypothesis",
    "pandera",
    "redis",
    "rq",
}


@dataclass(frozen=True)
class FullCode:
    parts: tuple[str, ...]  # what has to run first
    code: str  # the block, with spaces instead of dropped lines
    dropped: tuple[int, ...] = ()  # lines of the block, from 0
    missing: frozenset[str] = frozenset()

    @property
    def is_complete(self) -> bool:
        return not self.missing

    @property
    def is_worth_showing(self) -> bool:
        """Not only because of the import that everybody knows."""
        return self.is_complete and any(part != _IMPORT for part in self.parts)

    @property
    def before(self) -> str:
        return "".join(f"{part}\n\n" for part in self.parts)

    @property
    def text(self) -> str:
        return self.before + self.code


@dataclass(frozen=True)
class _Block:
    parts: list[str]  # the full code, ending with the block itself
    made: set[str]  # names from assignments, functions, and classes
    imports: dict[str, str]  # imported name -> the statement


class FullCodes:
    """Takes the Python blocks of one chapter in their order."""

    def __init__(self, index: dict[str, Snippet]):
        self._index = index
        self._by_code = {_key(s.code): s for s in index.values()}
        self._blocks: list[_Block] = []

    def add(self, code: str) -> FullCode:
        try:
            tree = ast.parse(code)
        except SyntaxError:  # a fragment with placeholders
            return FullCode((), code, missing=frozenset({"..."}))
        cleaned, dropped, sources = self._without_own_imports(code, tree)
        snippet = self._by_code.get(_key(code))
        required = self._marked_parts(snippet) if snippet else []
        imports: list[str] = []
        for name in sorted(_missing("\n".join([*required, cleaned]))):
            source = self._find(name)
            if source is None:
                continue
            if name in self._blocks[source].made:
                sources.add(source)
            else:
                imports.append(self._blocks[source].imports[name])
        found = [part for i in sorted(sources) for part in self._blocks[i].parts]
        before = list(dict.fromkeys([*found, *required]))
        missing = _missing("\n".join([*before, cleaned]))
        if "cp_model" in missing:
            imports.append(_IMPORT)
        have = "\n".join(before).splitlines()
        if needed := [i for i in dict.fromkeys(imports) if i not in have]:
            before.insert(0, "\n".join(needed))
        self._blocks.append(_Block([*before, cleaned], *_defined(cleaned)))
        missing = _missing("\n".join([*before, cleaned]))
        if snippet and snippet.mode == "compile":
            missing.add("...")
        return FullCode(
            tuple(part.strip() for part in before if part.strip()),
            cleaned,
            tuple(dropped),
            frozenset(missing),
        )

    def _marked_parts(self, snippet: Snippet) -> list[str]:
        order = execution_order(self._index, snippet.id)
        parts = [p for s in order for p in (s.setup, strip_notes(s.code)) if p.strip()]
        return parts[:-1]

    def _find(self, name: str, *, only_made: bool = False) -> int | None:
        """The nearest earlier block that defines or, if allowed, imports it."""
        for i in reversed(range(len(self._blocks))):
            block = self._blocks[i]
            if name in block.made or (not only_made and name in block.imports):
                return i
        return None

    def _without_own_imports(self, code: str, tree: ast.Module):
        """The code, its dropped lines, and the blocks that replace them."""
        lines = code.splitlines(keepends=True)
        dropped: list[int] = []
        sources: set[int] = set()
        for node in tree.body:
            if not isinstance(node, ast.ImportFrom) or not _is_own(node):
                continue
            found = {self._find(a.name, only_made=True) for a in node.names}
            if None in found or any(alias.asname for alias in node.names):
                continue
            sources |= {i for i in found if i is not None}
            assert node.end_lineno
            dropped += range(node.lineno - 1, node.end_lineno)
        for number in dropped:
            # Everything else stays where it is, also for the hover cards.
            lines[number] = " " * len(lines[number].rstrip("\n")) + "\n"
        return "".join(lines), dropped, sources


def _is_own(node: ast.Import | ast.ImportFrom) -> bool:
    """Whether it can only be a file that the chapter talks about."""
    if isinstance(node, ast.ImportFrom) and node.level:
        return True
    name = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
    package = (name or "").split(".")[0]
    return package not in EXTERNAL and find_spec(package) is None


def _key(code: str) -> str:
    return strip_notes(code).strip()


def _missing(code: str) -> set[str]:
    """Names that the code uses without defining them anywhere."""
    used: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Name):
            (used if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, _NAMED):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            # An own file that is still imported is not in the chapter.
            (used if _is_own(node) else bound).update(_imported(node))
    return used - bound - _KNOWN


_NAMED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPES = (*_NAMED, ast.Lambda, *_COMPREHENSIONS)


def _defined(code: str) -> tuple[set[str], dict[str, str]]:
    """Names for later blocks, so none from inside of functions."""
    made: set[str] = set()
    imports: dict[str, str] = {}
    todo: list[ast.AST] = [ast.parse(code)]
    while todo:
        node = todo.pop()
        if isinstance(node, _NAMED):
            made.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            if not _is_own(node):
                imports |= dict.fromkeys(_imported(node), ast.unparse(node))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            made.add(node.id)
        if not isinstance(node, _SCOPES):
            todo += ast.iter_child_nodes(node)
    return made, imports


def _imported(node: ast.Import | ast.ImportFrom) -> set[str]:
    return {(alias.asname or alias.name).split(".")[0] for alias in node.names}
