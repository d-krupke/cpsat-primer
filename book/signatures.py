"""Shortens what ty says about a name to what helps a reader of the book.

Created in December 2026 for the hover cards of the website, see `hovers`. For
example, `bound method CpModel.maximize(obj: LinearExpr | float |
signedinteger[_8Bit] | ... omitted 5 union elements) -> Unknown` becomes
`maximize(obj: LinearExpr | float)`, and `Literal[2000]` becomes `int`.
"""

import ast
import re
from dataclasses import dataclass

_RULER = re.compile(r"\n-{10,}\n")
_FUNCTION = re.compile(
    r"(?:(?P<method>bound method )(?P<owner>[\w@]+)\.|def |(?P<class>class ))"
    r"(?P<name>\w+)(?P<rest>\(.*)",
    re.DOTALL,
)
# NumPy's numbers work wherever Python's do; naming them all only hides the point.
# Until NumPy 2.5 they are `signedinteger[_8Bit]`, since NumPy 2.6 `int8`.
_NOISE = {"signedinteger", "unsignedinteger", "floating", "Unknown", "Any"}
_NOISE |= {f"{kind}{bits}" for kind in ("int", "uint") for bits in (8, 16, 32, 64)}
_NOISE |= {f"float{bits}" for bits in (16, 32, 64)}
_WIDTH = 60


@dataclass(frozen=True)
class Signature:
    text: str  # Python-like, e.g. `xs: list[IntVar]`
    owner: str = ""  # class of a method
    callable: bool = False
    type: str = ""  # of a variable
    doc: str = ""  # first paragraph of the documentation


def read_hover(name: str, hover: str) -> Signature | None:
    """None if ty does not know anything a reader could use."""
    head, *docs = _RULER.split(hover, maxsplit=1)
    doc = " ".join(docs[0].strip().split("\n\n")[0].split()) if docs else ""
    if re.fullmatch(r"<class '[\w.]+'>", head.strip()):
        return Signature(f"class {name}", callable=True, doc=doc)
    # Methods that can be called in several ways have one `def` for each of them.
    overloads = [_FUNCTION.fullmatch(s) for s in head.strip().split("\ndef ")[:1]]
    overloads += [_FUNCTION.fullmatch(f"def {s}") for s in head.split("\ndef ")[1:]]
    if first := overloads[0]:
        texts = [
            _function(match["name"], match["rest"]) for match in overloads if match
        ]
        known = dict.fromkeys(filter(None, texts))
        if not known:
            return None
        prefix = "class " if first["class"] else ""
        text = prefix + "\n".join(known)
        return Signature(text, first["owner"] or "", callable=True, doc=doc)
    kind = simplify_type(head)
    if kind in ("", "None", name):  # the name of a class in an annotation
        return None
    return Signature(f"{name}: {kind}", type=kind, doc=doc)


def simplify_type(text: str) -> str:
    """An empty string if nothing is known, or if it is no type of a value."""
    text = re.sub(r"\| \.\.\. omitted \d+ union elements", "", text)
    text = re.sub(r" \(\w+\)$|(?<=\w)\*", "", text.strip())  # `float (Final)`
    try:
        node = _simplify(ast.parse(text, mode="eval").body)
    except SyntaxError:  # modules, classes, and unnamed functions
        return ""
    return ast.unparse(node).replace("cp_model.", "") if node else ""


def _function(name: str, rest: str) -> str | None:
    rest = re.sub(r"\| \.\.\. omitted \d+ union elements", "", rest)
    try:
        [function] = ast.parse(f"def {name}{rest}: ...").body
    except (SyntaxError, ValueError):  # overloads have several signatures
        return None
    assert isinstance(function, ast.FunctionDef)
    everything = function.args
    for arg in (
        *everything.posonlyargs,
        *everything.args,
        *everything.kwonlyargs,
        *filter(None, (everything.vararg, everything.kwarg)),
    ):
        arg.annotation = _simplify(arg.annotation) if arg.annotation else None
    returns = _simplify(function.returns) if function.returns else None
    end = f" -> {ast.unparse(returns)}" if returns else ""
    parts = [_spaced(part) for part in _split(ast.unparse(everything))]
    text = f"{name}({', '.join(parts)}){end}"
    if len(text) <= _WIDTH:
        return text
    lines = "".join(f"    {part},\n" for part in parts)
    return f"{name}(\n{lines}){end}"


def _spaced(argument: str) -> str:
    """`x: int=1` as `x: int = 1`, which `ast` does not do."""
    name, colon, rest = argument.partition(": ")
    return name + colon + rest.replace("=", " = ", 1) if colon else argument


def _split(arguments: str) -> list[str]:
    """Split at commas that are not inside of brackets or strings."""
    parts, depth, quote = [""], 0, ""
    for char in arguments:
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        depth += (char in "([{") - (char in ")]}") if not quote else 0
        if char == "," and not depth and not quote:
            parts.append("")
        else:
            parts[-1] += char
    return [part.strip() for part in parts if part.strip()]


def _simplify(node: ast.expr) -> ast.expr | None:
    """None stands for an unknown type."""
    if isinstance(node, ast.Name):
        return None if node.id in _NOISE or node.id.startswith("_") else node
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _union(node)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _simplify(node.left)  # `str & ~AlwaysFalsy` after an `if`
    if isinstance(node, ast.Subscript):
        return _generic(node)
    if isinstance(node, ast.Constant):
        return node if node.value in (None, ...) else None
    if isinstance(node, ast.Attribute) and node.attr != "Field":
        return node
    return None


def _union(node: ast.BinOp) -> ast.expr | None:
    members: dict[str, ast.expr] = {}
    zero = False  # `sum` starts with 0, which is of no interest
    unknown = False
    todo: list[ast.expr] = [node]
    while todo:
        part = todo.pop()
        if isinstance(part, ast.BinOp) and isinstance(part.op, ast.BitOr):
            todo += [part.right, part.left]
        elif ast.unparse(part) == "Literal[0]":
            zero = True
        elif simple := _simplify(part):
            members.setdefault(ast.unparse(simple), simple)
        else:
            unknown = True
    if unknown and members.keys() == {"None"}:
        return None
    if zero and "LinearExpr" not in members:
        members.setdefault("int", ast.Name("int"))
    result = None
    for member in members.values():
        result = ast.BinOp(result, ast.BitOr(), member) if result else member
    return result


def _generic(node: ast.Subscript) -> ast.expr | None:
    name = ast.unparse(node.value)
    inner = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    if name == "Literal":
        kinds = {
            ast.unparse(value.value)  # member of an enum
            if isinstance(value, ast.Attribute)
            else type(ast.literal_eval(value)).__name__
            for value in inner
        }
        return ast.Name(kinds.pop()) if len(kinds) == 1 else None
    if name in _NOISE or name == "bool":  # `bool[bool]` is NumPy's
        return None
    if name == "dataclasses.Field":
        return _simplify(inner[0])
    parts = [_simplify(part) for part in inner]
    known = [part for part in parts if part]
    if len(known) < len(parts):  # `list[Unknown]` is still a list
        if not (known and name in ("dict", "defaultdict")):
            return node.value
        known = [
            part or (raw if ast.unparse(raw) == "Any" else ast.Constant(...))
            for part, raw in zip(parts, inner)
        ]
    index = known[0] if len(known) == 1 else ast.Tuple(known)
    return ast.Subscript(node.value, index)
