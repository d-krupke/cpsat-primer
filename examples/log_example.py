"""
The model behind the example logs in the chapters "Parameters" and
"Understanding the CP-SAT Log": plan which products to make in which week.
Created in December 2026, so the logs can be repeated with every new version.

    python examples/log_example.py                 # the log of the chapters
    python examples/log_example.py --small         # a model that is solved quickly
    python examples/log_example.py --subsolvers    # who runs with how many workers

After an update of CP-SAT, copy the parts shown in the chapters from the new
output. The times and the order of the solutions differ from run to run.
"""

import random
import re
import sys
from collections.abc import Callable

from ortools.sat.python import cp_model

WORKERS = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 64]


def build_model(products: int = 40, weeks: int = 6, seed: int = 0) -> cp_model.CpModel:
    """Maximize the profit of a production plan with lots, setups, and storage."""
    rng = random.Random(seed)
    model = cp_model.CpModel()
    lots = cp_model.Domain.from_values([0, 20, 30, 40, 60, 100])
    profit = []
    amounts, setups = {}, {}
    for p in range(products):
        price, storage_cost, setup_cost = (
            rng.randint(8, 20),
            rng.randint(1, 3),
            rng.randint(100, 400),
        )
        stock = 0
        for w in range(weeks):
            amounts[p, w] = model.new_int_var_from_domain(lots, f"amount_{p}_{w}")
            setups[p, w] = model.new_bool_var(f"setup_{p}_{w}")
            model.add(amounts[p, w] == 0).only_enforce_if(~setups[p, w])
            sold = model.new_int_var(0, rng.choice([15, 30, 45, 60]), f"sold_{p}_{w}")
            left = model.new_int_var(0, 80, f"stock_{p}_{w}")
            model.add(stock + amounts[p, w] == sold + left)
            stock = left
            profit += [price * sold, -storage_cost * left, -setup_cost * setups[p, w]]
        # A mistake that easily happens: this variable is never used.
        model.new_bool_var(f"discontinued_{p}")
    hours = {p: rng.randint(2, 9) for p in range(products)}
    for w in range(weeks):
        model.add(
            sum(hours[p] * amounts[p, w] + 40 * setups[p, w] for p in range(products))
            <= 75 * products
        )
        # Some products need the same tool, which is only there once per week.
        for _ in range(products // 4):
            group = rng.sample(range(products), 4)
            model.add_at_most_one(setups[p, w] for p in group)
    for _ in range(products // 2):
        # Offer at least one of two similar products in each half of the plan.
        a, b = rng.sample(range(products), 2)
        for half in (range(weeks // 2), range(weeks // 2, weeks)):
            model.add_bool_or(setups[p, w] for p in (a, b) for w in half)
    model.maximize(sum(profit))
    return model


def solve(
    model: cp_model.CpModel,
    workers: int,
    seconds: float,
    log: Callable[[str], None] | None = None,
) -> cp_model.CpSolverStatus:
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = workers
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.log_search_progress = True
    if log:
        solver.parameters.log_to_stdout = False
        solver.log_callback = log
    return solver.solve(model)


def print_subsolvers() -> None:
    """The subsolvers of each kind, as the log lists them."""
    for workers in WORKERS:
        lines: list[str] = []
        solve(build_model(), workers, 1.0, lines.append)
        print(f"\n--- {workers} workers")
        kinds = re.compile(r"^\d+ .*subsolvers?: \[")
        for line in "\n".join(lines).splitlines():
            if kinds.match(line) or line.startswith("Starting"):
                print(line)


if __name__ == "__main__":
    if "--subsolvers" in sys.argv:
        print_subsolvers()
    elif "--small" in sys.argv:
        solve(build_model(products=12, weeks=4), workers=16, seconds=30)
    else:
        solve(build_model(), workers=16, seconds=30)
