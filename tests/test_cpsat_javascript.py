"""Compare the website's JavaScript interface with Python, created in December 2026.

The interface comes from or-tools-wasm. A constraint that is translated slightly
wrong would not fail but give wrong results, for example after an update or for a
newer Python version. So both languages build the same models, which have to be equal as
OR-Tools' own CpModelProto; the order of the terms in a sum does not matter.
Every scenario starts with a `model`, the integer variables x, y, z from -5 to
20, and the Boolean variables a, b, c. Add one for every new method.
"""

import atexit
import json
import re
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import mkdtemp
from typing import NamedTuple

import pytest
from google.protobuf import json_format, text_format
from ortools.sat import cp_model_pb2
from ortools.sat.python import cp_model

from book.config import ROOT
from book.web_widgets import copy_widgets


# Python only: pandas, files, or what `CpModel.modelProto` offers in JavaScript.
WITHOUT_COUNTERPART = {
    "add_reservoir_constraint_with_active": "addReservoirConstraint has actives",
    "export_to_file": "browsers have no files",
    "get_or_make_boolean_index": "the variable's index",
    "get_or_make_index_from_constant": "newConstant",
    "get_or_make_variable_index": "internal",
    "is_boolean_value": "internal",
    "negated": "the variable's not()",
    "proto": "modelProto",
    "rebuild_constant_map": "internal",
}
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")


class Scenario(NamedTuple):
    python: str
    javascript: str


def same(code: str) -> Scenario:
    """For code that only differs in the method's name."""
    head, _, rest = code.partition("(")
    words = head.split("_")
    name = words[0] + "".join(word.title() for word in words[1:])
    return Scenario(code, f"{name}({rest}")


PYTHON_START = """
x, y, z = (model.new_int_var(-5, 20, n) for n in "xyz")
a, b, c = (model.new_bool_var(n) for n in "abc")
"""
JAVASCRIPT_START = """
const [x, y, z] = [..."xyz"].map((n) => model.newIntVar(-5, 20, n));
const [a, b, c] = [..."abc"].map((n) => model.newBoolVar(n));
"""
_TASKS = Scenario(
    """
i = model.new_interval_var(x, 3, y, "i")
j = model.new_optional_interval_var(y, z, 2 * x + 1, a, "j")
k = model.new_fixed_size_interval_var(z + 1, 4, "k")
l = model.new_optional_fixed_size_interval_var(2 * x, 5, ~b, "l")
""",
    """
const i = model.newIntervalVar(x, 3, y, "i");
const j = model.newOptionalIntervalVar(y, z, x.times(2).plus(1), a, "j");
const k = model.newFixedSizeIntervalVar(z.plus(1), 4, "k");
const l = model.newOptionalFixedSizeIntervalVar(x.times(2), 5, b.not(), "l");
""",
)


def _with_tasks(python: str, javascript: str) -> Scenario:
    return Scenario(_TASKS.python + python, _TASKS.javascript + javascript)


SCENARIOS = {
    # Every comparison once; the constants on both sides have to be combined.
    "comparisons": Scenario(
        """
model.add(2 * x + 3 <= y - 4)
model.add(x < 7)
model.add(x - y >= z + 1)
model.add(x > y)
model.add(x + x == 3 * y)
model.add(x + 2 != y)
model.add(sum([x, y, 5]) <= 9)
""",
        """
model.add(x.times(2).plus(3).le(y.minus(4)));
model.add(x.lt(7));
model.add(x.minus(y).ge(z.plus(1)));
model.add(x.gt(y));
model.add(x.plus(x).eq(y.times(3)));
model.add(x.plus(2).ne(y));
model.add(sum([x, y, 5]).le(9));
""",
    ),
    "canceled variables": Scenario(
        "model.add(x - x + y <= 3)", "model.add(x.minus(x).plus(y).le(3))"
    ),
    "negated Booleans in sums": Scenario(
        "model.add(~a + 2 * ~b + c <= 2)",
        "model.add(sum(a.not(), b.not().times(2), c).le(2))",
    ),
    "trivial constraints": Scenario(
        "model.add(True)\nmodel.add(False)", "model.add(true); model.add(false);"
    ),
    "linear with bounds": same("model.add_linear_constraint(x, -2, 7)"),
    "domains": Scenario(
        """
d = cp_model.Domain.from_intervals([[8, 9], [1], [2, 4]])
model.new_int_var_from_domain(d, "d")
model.new_int_var_from_domain(cp_model.Domain.from_values([7, 3, 4]), "v")
model.new_int_var_from_domain(d.complement().intersection_with(
    cp_model.Domain(-3, 30)), "w")
model.new_int_var_from_domain(d.negation().union_with(cp_model.Domain(0, 0)), "n")
model.add_linear_expression_in_domain(x + y + 1, d)
""",
        """
const d = Domain.fromIntervals([[8, 9], [1], [2, 4]]);
model.newIntVarFromDomain(d, "d");
model.newIntVarFromDomain(Domain.fromValues([7, 3, 4]), "v");
const inside = d.complement().intersectionWith(new Domain(-3, 30));
model.newIntVarFromDomain(inside, "w");
model.newIntVarFromDomain(d.negation().unionWith(new Domain(0)), "n");
model.addLinearExpressionInDomain(x.plus(y).plus(1), d);
""",
    ),
    # 2^53 + 1 is the first integer that JavaScript's numbers cannot store.
    "64-bit integers": Scenario(
        """
big = model.new_int_var(-(2**62), 9007199254740993, "big")
model.add(3 * big + 4503599627370497 * x <= 2**60 + 1)
model.add_hint(big, 9007199254740993)
model.new_constant(2**61 + 1)
""",
        """
const big = model.newIntVar(-(2n ** 62n), 9007199254740993n, "big");
const left = big.times(3).plus(x.times(4503599627370497));
model.add(left.le(2n ** 60n + 1n));
model.addHint(big, 9007199254740993n);
model.newConstant(2n ** 61n + 1n);
""",
    ),
    "enforcement": Scenario(
        """
model.add(x <= 3).only_enforce_if(a)
model.add(x >= 3).only_enforce_if(~a, b)
model.add_bool_or(a, b).only_enforce_if([c, ~b])
model.add(y == 3).only_enforce_if(True)
model.add(y == 4).with_name("named")
""",
        """
model.add(x.le(3)).onlyEnforceIf(a);
model.add(x.ge(3)).onlyEnforceIf(a.not(), b);
model.addBoolOr(a, b).onlyEnforceIf([c, b.not()]);
model.add(y.eq(3)).onlyEnforceIf(true);
model.add(y.eq(4)).withName("named");
""",
    ),
    "implication": Scenario(
        "model.add_implication(a, ~b)", "model.addImplication(a, b.not())"
    ),
    "or": Scenario("model.add_bool_or([a, ~b])", "model.addBoolOr([a, b.not()])"),
    "at least one": same("model.add_at_least_one([a, b])"),
    "and": same("model.add_bool_and(a, b)"),
    "xor": same("model.add_bool_xor(a, b, c)"),
    "at most one": same("model.add_at_most_one(a, b, c)"),
    "exactly one": Scenario(
        "model.add_exactly_one([a, b])\nmodel.add_exactly_one(b, c)",
        "model.addExactlyOne([a, b]); model.addExactlyOne(b, c)",
    ),
    "constants as literals": Scenario(
        "model.add_bool_or([a, False, True, False])",
        "model.addBoolOr([a, false, true, false])",
    ),
    "map domain": same("model.add_map_domain(x, [a, b, c], 4)"),
    "all different": Scenario(
        "model.add_all_different(x, y + 1, 2 * z, 7)",
        "model.addAllDifferent(x, y.plus(1), z.times(2), 7)",
    ),
    "max": Scenario(
        "model.add_max_equality(z, [x + 1, y, 3])",
        "model.addMaxEquality(z, [x.plus(1), y, 3])",
    ),
    "min": Scenario(
        "model.add_min_equality(z, x + 1, y, 3)",
        "model.addMinEquality(z, x.plus(1), y, 3)",
    ),
    "abs": Scenario(
        "model.add_abs_equality(z, x - y + 2)",
        "model.addAbsEquality(z, x.minus(y).plus(2))",
    ),
    "division": same("model.add_division_equality(z, x, 3)"),
    "modulo": same("model.add_modulo_equality(z, x, 3)"),
    "multiplication": same("model.add_multiplication_equality(z, [x, y])"),
    "element": Scenario(
        "model.add_element(x + 1, [y, 4, ~a, 2 * z], z)",
        "model.addElement(x.plus(1), [y, 4, a.not(), z.times(2)], z)",
    ),
    # Python writes the same equation with the opposite signs.
    "element with a fixed index": Scenario(
        "model.add(z == x)", "model.addElement(1, [y, x], z)"
    ),
    "inverse": same("model.add_inverse([x, y, z], [z, y, x])"),
    "allowed assignments": same(
        "model.add_allowed_assignments([x, y], [[1, 2], [3, 4]])"
    ),
    "forbidden assignments": same(
        "model.add_forbidden_assignments([x, y], [[1, 2], [3, 4]])"
    ),
    "automaton": same("model.add_automaton([x, y], 0, [1, 2], [[0, 5, 1], [1, 6, 2]])"),
    "circuit": Scenario(
        "model.add_circuit([(0, 1, a), (1, 0, ~b), (1, 1, True)])",
        "model.addCircuit([[0, 1, a], [1, 0, b.not()], [1, 1, true]])",
    ),
    "multiple circuit": same(
        "model.add_multiple_circuit([[0, 1, a], [1, 0, b], [1, 1, c]])"
    ),
    "no overlap": _with_tasks(
        "model.add_no_overlap([i, j, k, l])", "model.addNoOverlap([i, j, k, l])"
    ),
    "no overlap in 2D": _with_tasks(
        "model.add_no_overlap_2d([i, j], [k, l])",
        "model.addNoOverlap2D([i, j], [k, l])",
    ),
    "cumulative": _with_tasks(
        "model.add_cumulative([i, j, k], [2, z, x + 1], y)",
        "model.addCumulative([i, j, k], [2, z, x.plus(1)], y)",
    ),
    "reservoir": same("model.add_reservoir_constraint([x, y, 3], [2, -1, z], -1, 5)"),
    "reservoir with optional changes": Scenario(
        "model.add_reservoir_constraint_with_active([x, y], [2, -1], [a, ~b], 0, 5)",
        "model.addReservoirConstraint([x, y], [2, -1], 0, 5, [a, b.not()])",
    ),
    "minimize": Scenario(
        "model.minimize(2 * x - y + 3)", "model.minimize(x.times(2).minus(y).plus(3))"
    ),
    "maximize": Scenario(
        "model.maximize(2 * x - y + 3)", "model.maximize(x.times(2).minus(y).plus(3))"
    ),
    "fractions": Scenario(
        "model.minimize(x)\nmodel.maximize(0.5 * x - 3 * y + 0.25)",
        "model.minimize(x); model.maximize(x.times(0.5).minus(y.times(3)).plus(0.25))",
    ),
    "cleared objective": Scenario(
        "model.maximize(x)\nmodel.clear_objective()",
        "model.maximize(x); model.clearObjective();",
    ),
    "strategy": Scenario(
        "model.add_decision_strategy([x, y, ~a], cp_model.CHOOSE_MIN_DOMAIN_SIZE, "
        "cp_model.SELECT_MAX_VALUE)",
        'model.addDecisionStrategy([x, y, a.not()], "CHOOSE_MIN_DOMAIN_SIZE", '
        '"SELECT_MAX_VALUE")',
    ),
    "hints": Scenario(
        "model.add_hint(x, 3)\nmodel.add_hint(a, True)\nmodel.add_hint(~b, True)",
        "model.addHint(x, 3); model.addHint(a, true); model.addHint(b.not(), true);",
    ),
    "cleared hints": Scenario(
        "model.add_hint(x, 3)\nmodel.clear_hints()\nmodel.add_hint(y, 4)",
        "model.addHint(x, 3); model.clearHints(); model.addHint(y, 4);",
    ),
    "assumptions": Scenario(
        "model.add_assumption(a)\nmodel.add_assumptions([~b, c])",
        "model.addAssumption(a); model.addAssumptions([b.not(), c]);",
    ),
    "cleared assumptions": Scenario(
        "model.add_assumption(a)\nmodel.clear_assumptions()",
        "model.addAssumption(a); model.clearAssumptions();",
    ),
    "names": Scenario(
        'model.name = "m"\nmodel.add(x <= 3).with_name("c")\nmodel.remove_all_names()',
        'model.name = "m"; model.add(x.le(3)).withName("c"); model.removeAllNames();',
    ),
}


@cache
def _library() -> Path:
    """The interface next to the solver, as on the website."""
    folder = Path(mkdtemp(prefix="cpsat-"))
    atexit.register(shutil.rmtree, folder)
    solver = ROOT / "wasm" / "prebuilt"
    assert copy_widgets(["knapsack"], ROOT / "widgets", solver, folder) == []
    (folder / "package.json").write_text('{ "type": "module" }')
    return folder / "cpsat" / "cp_model.js"


def _node(code: str) -> str:
    """Run `code` with what it needs from the interface."""
    start = f"""import "{(ROOT / "wasm" / "node.mjs").as_uri()}";
    import {{ CpModel, Domain, sum }} from "{_library().as_uri()}";"""
    command = ["node", "--input-type=module", "--eval", start + code]
    done = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
    assert done.returncode == 0, done.stderr
    return done.stdout


@cache
def _javascript_models() -> dict[str, str]:
    """All models at once, because starting Node takes longest."""
    start = (
        "const models = {}; const text = (_, v) => typeof v === 'bigint' ? `${v}` : v;"
    )
    blocks = [
        f"{{ const model = new CpModel(); {JAVASCRIPT_START} {scenario.javascript};\n"
        f"models[{json.dumps(name)}] = JSON.stringify(model.modelProto, text); }}"
        for name, scenario in SCENARIOS.items()
    ]
    end = "console.log(JSON.stringify(models));"
    return json.loads(_node("\n".join([start, *blocks, end])))


def _python_model(code: str) -> cp_model_pb2.CpModelProto:
    model = cp_model.CpModel()
    exec(PYTHON_START + code, {"model": model, "cp_model": cp_model})
    return text_format.Parse(str(model.proto), cp_model_pb2.CpModelProto())


def normalize(message) -> None:
    """Order the terms of every sum by their variable, in place.

    A missing scaling factor means 1, which only Python writes.
    """
    names = {field.name for field in message.DESCRIPTOR.fields}
    if "scaling_factor" in names and message.scaling_factor == 1:
        message.ClearField("scaling_factor")
    if {"vars", "coeffs"} <= names:
        terms = sorted(zip(message.vars, message.coeffs, strict=True))
        message.vars[:] = [var for var, _ in terms]
        message.coeffs[:] = [coeff for _, coeff in terms]
    for field, value in message.ListFields():
        if field.message_type:
            for item in value if field.is_repeated else [value]:
                normalize(item)


@pytest.mark.parametrize("name", SCENARIOS)
def test_same_model(name: str):
    expected = _python_model(SCENARIOS[name].python)
    text = _javascript_models()[name]
    actual = json_format.Parse(text, cp_model_pb2.CpModelProto())
    normalize(expected)
    normalize(actual)
    assert text_format.MessageToString(actual) == text_format.MessageToString(expected)


def test_complete():
    """Every method of Python's model exists and is compared, or has a reason."""
    code = """console.log(JSON.stringify([CpModel, Object.getPrototypeOf(CpModel)]
    .flatMap((c) => Object.getOwnPropertyNames(c.prototype))))"""
    javascript = {name.lower() for name in json.loads(_node(code))}
    python = {
        name
        for name in dir(cp_model.CpModel)
        if name.islower() and not name.startswith("_") and not name.endswith("_series")
    }
    missing = {n for n in python if n.replace("_", "") not in javascript}
    assert missing == WITHOUT_COUNTERPART.keys()
    used = set(re.findall(r"model\.(\w+)", f"{PYTHON_START} {SCENARIOS}"))
    untested = {"clone", "has_objective", "model_proto", "model_stats", "validate"}
    getters = {name for name in python if name.startswith("get_")}
    assert python - used - untested - getters - WITHOUT_COUNTERPART.keys() == set()
