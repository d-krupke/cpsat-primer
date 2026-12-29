"""Draw all plots, or those with the given names, into `images/`.

    uv run --no-sync python -m plots [name ...]

Created in December 2026, see `plots/__init__.py`.
"""

import argparse

from matplotlib.pyplot import close

from . import comparisons, curves, packing, routes, schedules
from .output import save
from .paths import ROOT
from .style import use_style

#: The file name in `images/` and the function that draws it.
PLOTS = {
    "cvrp_example": routes.vehicle_routes,
    "dense_packing": packing.dense_packing,
    "packing_percentage": packing.packed_rectangles,
    "packing_plot_solved": packing.solved_instances,
    "production_example_cost_components": curves.component_costs,
    "production_example_selling_price": curves.selling_prices,
    "pwla": curves.bulk_order,
    "scatter_performance_zones": comparisons.delivery_metrics,
    "scatter_tsp": comparisons.tsp_models,
    "scheduling_example": schedules.meetings,
    "scheduling_multiple_resources": schedules.meetings_with_rooms,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join(PLOTS))
    names = parser.parse_args().names or list(PLOTS)
    if unknown := set(names) - set(PLOTS):
        parser.error(f"unknown plots: {', '.join(sorted(unknown))}")
    use_style()
    for name in names:
        figure = PLOTS[name]()
        sizes = [
            path.stat().st_size // 1024 for path in save(figure, name, ROOT / "images")
        ]
        close(figure)
        print(f"{name}: png {sizes[0]}, pdf {sizes[1]}, svg {sizes[2]} KiB")


if __name__ == "__main__":
    main()
