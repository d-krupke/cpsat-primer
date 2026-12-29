"""Examples of the chapters in JavaScript, created in December 2026.

`widgets/example/code/*.js` are translations as a reader could edit them on the
website. The Python side is taken from the chapters, so a change there that is
not repeated in JavaScript fails. Both have to build the same model and get the
same status and objective, and Python has to accept JavaScript's solution.

To add an example, write its JavaScript and list where its Python code is.
"""

import contextlib
import io
import json
import re
import shutil
import subprocess
from typing import Any, NamedTuple

import pytest
from google.protobuf import json_format, text_format
from ortools.sat import cp_model_pb2
from ortools.sat.python import cp_model
from test_cpsat_javascript import normalize

from book.config import ROOT
from book.web_widgets import copy_widgets

SOURCES = ROOT / "widgets" / "example" / "code"
EDGES = """(1, 2): 16, (2, 1): 19, (0, 2): 22, (2, 0): 14, (3, 0): 15,
    (3, 1): 28, (3, 2): 25, (0, 3): 24, (1, 3): 11, (2, 3): 27}"""


class Python(NamedTuple):
    """The code blocks of `chapter` that contain one of these texts each."""

    chapter: str
    texts: list[str]
    setup: str = ""


MODEL = "model = cp_model.CpModel()\n"
EXAMPLES = {
    "first_model": Python("example", ["model.maximize(30 * x + 50 * y)"]),
    "lexicographic": Python("modelling", ["second_objective = 10"]),
    "integer_infeasibility": Python("modelling", ["model.add(4 - x == 2 * y)"]),
    "truck": Python("modelling", ['new_bool_var("truck_a")'], MODEL),
    "allowed_assignments": Python("modelling", ["allowed_assignments = ["]),
    "element": Python("modelling", ["model.add_element("]),
    "inverse": Python("modelling", ["model.add_inverse("]),
    "circuit": Python("advanced_modelling", ['print("Tour:", tour)']),
    "shortest_path": Python("advanced_modelling", ['print("Path:", path)']),
    "meetings": Python(
        "advanced_modelling",
        ["def t_to_idx", "2 hours", "list(interval_vars.values())", "idx_to_t(start"],
    ),
    "meetings_with_rooms": Python(
        "advanced_modelling",
        ["def t_to_idx", '"meeting_g"', "room_vars = {", "for name in meetings])"],
    ),
    "packing": Python(
        "advanced_modelling",
        [
            '"Rectangle", ["width", "height"])',
            "container.width - box.width",
            "start=x_vars[i]",
        ],
    ),
    "packing_with_rotations": Python(
        "advanced_modelling",
        [
            '"Rectangle", ["width", "height", "value"])',
            "rotated_vars = [",
            "from_values([box.width, box.height])",
            "packed_vars = [",
            "sum(box.value * x",
        ],
    ),
    "automaton": Python("advanced_modelling", ["transition_triples = ["]),
    "reservoir": Python("advanced_modelling", ["level_changes=[a, -30, 100 - a]"]),
    "assumptions": Python("parameters", ["model.add_assumptions([indicator_1"]),
    "solution_callback": Python(
        "parameters",
        ["class MySolutionCallback"],
        MODEL + 'x = model.new_int_var(0, 100, "x")\nmodel.maximize(x)\n'
        "solver = cp_model.CpSolver()\n",
    ),
    "facility_location": Python("test_driven_optimization", ["# 4. Constraints"]),
}
# Examples that only build a model are solved here, in both languages.
RESULT = """
import { CpSolver as Solver$ } from "cpsat";
const used$ = typeof solver === "undefined" ? new Solver$() : solver;
if (typeof solver === "undefined") await used$.solve(model);
const text$ = (_, v) => (typeof v === "bigint" ? String(v) : v);
export const result = JSON.stringify({
  model: JSON.stringify(model.modelProto, text$),
  status: used$.statusName(),
  solution: (used$.responseProto.solution ?? []).map(String),
  objective: used$.hasSolution() ? used$.objectiveValue : null,
});
"""


def _python_code(example: Python) -> str:
    chapter = (ROOT / "chapters" / f"{example.chapter}.md").read_text("utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", chapter, re.S | re.M)
    found = [[b for b in blocks if text in b] for text in example.texts]
    for text, matches in zip(example.texts, found, strict=True):
        assert len(matches) == 1, f"{len(matches)} code blocks contain {text!r}"
    code = "\n".join([example.setup, *(matches[0] for matches in found)])
    # The chapter shortens the graph, which is no Python.
    return code.replace("...(2, 3): 27}", EDGES)


@pytest.fixture(scope="module")
def javascript(tmp_path_factory) -> dict:
    if not shutil.which("node"):
        pytest.skip("needs Node")
    folder = tmp_path_factory.mktemp("examples")
    solver = ROOT / "wasm" / "prebuilt"
    assert copy_widgets(["knapsack"], ROOT / "widgets", solver, folder) == []
    (folder / "package.json").write_text('{ "type": "module" }')
    names = sorted(path.stem for path in SOURCES.glob("*.js"))
    lines = ["const results = {}; const print = console.log; console.log = () => {};"]
    for name in names:
        code = (SOURCES / f"{name}.js").read_text("utf-8") + RESULT
        code = code.replace('"cpsat"', '"./cpsat/cp_model.js"')
        (folder / f"{name}.js").write_text(code, "utf-8")
        lines.append(f'results.{name} = (await import("./{name}.js")).result;')
    lines.append("print(JSON.stringify(results));")
    (folder / "all.js").write_text("\n".join(lines))
    command = ["node", "--import", (ROOT / "wasm/node.mjs").as_uri()]
    command.append(str(folder / "all.js"))
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return {name: json.loads(text) for name, text in json.loads(done.stdout).items()}


def test_all_examples_are_compared():
    assert {path.stem for path in SOURCES.glob("*.js")} == EXAMPLES.keys()


@pytest.mark.parametrize("name", EXAMPLES)
def test_same_as_in_the_chapter(name: str, javascript):
    space: dict[str, Any] = {"cp_model": cp_model}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(_python_code(EXAMPLES[name]), space)
    model, solver = space["model"], space.get("solver")
    if solver is None:
        solver = cp_model.CpSolver()
        solver.solve(model)
    actual = javascript[name]

    expected_proto = text_format.Parse(str(model.proto), cp_model_pb2.CpModelProto())
    actual_proto = json_format.Parse(actual["model"], cp_model_pb2.CpModelProto())
    for proto in (expected_proto, actual_proto):
        normalize(proto)
    to_text = text_format.MessageToString
    assert to_text(actual_proto) == to_text(expected_proto)

    status = solver.status_name(solver.response_proto.status)
    assert actual["status"] == status
    if actual["objective"] is None:
        return
    assert actual["objective"] == solver.objective_value
    for index, value in enumerate(actual["solution"]):
        model.add(model.get_int_var_from_proto_index(index) == int(value))
    assert cp_model.CpSolver().solve(model) == cp_model.OPTIMAL
