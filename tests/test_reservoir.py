"""Check the reservoir example with variable level changes (needs OR-Tools >= 9.15).

Created in December 2026, when the chapter changed its claim that level changes
must be constant (google/or-tools discussion #4586). These tests pin the numbers
that the text states.
"""

from _snippets import run_snippet
from _solve import solve
from ortools.sat.python import cp_model


def test_variable_level_change_needs_thirty_kg_from_a():
    """The consumption of 30 kg at time 2 lies between A (time 1) and B (time 3),
    so A alone must cover it: the minimum is a = 30, and a = 29 is infeasible."""
    namespace = run_snippet("advanced_modelling/reservoir_variable_level_changes")
    status, solver = solve(namespace["model"])
    assert status == cp_model.OPTIMAL
    assert solver.value(namespace["a"]) == 30

    namespace = run_snippet("advanced_modelling/reservoir_variable_level_changes")
    namespace["model"].add(namespace["a"] == 29)
    assert solve(namespace["model"])[0] == cp_model.INFEASIBLE


def test_same_time_changes_compensate_each_other():
    """With times [1, 2, 2], as described in the text, the consumption and B's
    production share time 2. The level is only checked after all changes at a
    time, so B's 70 kg cover the 30 kg taken out and the minimum drops to a = 0."""
    model = cp_model.CpModel()
    a = model.new_int_var(0, 100, "a")
    model.add_reservoir_constraint(
        times=[1, 2, 2],
        level_changes=[a, -30, 100 - a],
        min_level=0,
        max_level=100,
    )
    model.minimize(a)
    status, solver = solve(model)
    assert status == cp_model.OPTIMAL
    assert solver.value(a) == 0
