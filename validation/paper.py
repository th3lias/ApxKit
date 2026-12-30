"""
Compare with the published results of arXiv:2506.24054, function by function.

The points and functions are the published ones, see :mod:`apxkit.paper`::

    python -m validation.paper 5 4      # compute what is missing for d = 5, scale 4, and compare
    python -m validation.paper          # compare everything that is in results/paper/store

The published errors are read from the history of the repository (branch main), since the files in
``results/final_results`` of this branch belong to the first arXiv version.

The family NOISE is left out, because its random values are not repeated. So are errors that are
only rounding errors, i.e. smaller than 1e-10 times the error of the best constant.
"""

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from apxkit import Backend, paper
from apxkit.experiments import PAPER_HIGH_DIM, PAPER_LOW_DIM
from apxkit.store import ResultStore

ROOT = Path(__file__).parents[1]
COMMIT = "d49bdef"  # branch main, December 2026
GRID_TYPES = {"Smolyak": "SPARSE", "LS uniform": "UNIFORM", "LS Chebyshev": "CHEBYSHEV"}


def published_errors(dims: list[int]) -> pd.Series:
    """The published L_2 errors; the index is (dim, scale, grid_type, f_name)."""
    decades = {(d - 1) // 10 * 10 for d in dims}  # one file for d = 11, ..., 20, and so on
    names = {f"high_dim/results_numerical_experiments_{n + 1}_to_{n + 10}.csv" if n else
             "low_dim/results_numerical_experiments.csv" for n in decades}
    keys, tables = ["dim", "scale", "grid_type", "f_name"], []
    for name in sorted(names):
        text = subprocess.run(["git", "show", f"{COMMIT}:results/final_results/{name}"], cwd=ROOT,
                              check=True, capture_output=True).stdout
        tables.append(pd.read_csv(io.BytesIO(text), usecols=[*keys, "ell_2_error"]))
    return pd.concat(tables).set_index(keys)["ell_2_error"].sort_index(kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dim", type=int, nargs="?")
    parser.add_argument("scale", type=int, nargs="?")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results", type=Path, default=ROOT / "results/paper")
    arguments = parser.parse_args()
    store = ResultStore(arguments.results / "store")
    tasks = PAPER_LOW_DIM.tasks() + PAPER_HIGH_DIM.tasks()
    if arguments.dim is not None:
        tasks = [t for t in tasks if (t.dim, t.scale) == (arguments.dim, arguments.scale)]
        if not tasks:
            parser.error("the paper has no such dimension and scale")
        for task in tasks:
            task.run(store, Backend.create(arguments.device, "double"))

    found = [(task, family, record) for task in tasks for family in task.families
             if family != "NOISE" and (record := store.load(task.config(family))) is not None]
    if not found:
        parser.error(f"there are no results in {store.directory}")
    published = published_errors(sorted({task.dim for task, _, _ in found}))

    rows = []
    for task, family, record in found:
        result = record["result"]
        old = published[task.dim, task.scale, GRID_TYPES[task.method_name], family].to_numpy()
        new, variation = np.array(result["ell_2_error"]), np.array(result["ell_2_variation"])
        assert len(old) == len(new) == paper.N_FUNCTIONS
        visible = old > 1e-10 * variation
        rows += [(task.dim, task.scale, task.method_name, family, abs(q - 1))
                 for q in new[visible] / old[visible]]
    table = pd.DataFrame(rows, columns=["dim", "scale", "method", "family", "deviation"])
    summary = table.groupby(["dim", "scale", "method"], sort=False)["deviation"]
    print("Relative deviation of the errors from the published ones:")
    print(summary.agg(functions="size", median="median", largest="max").to_string(
        float_format=lambda value: f"{value:.0e}"))
    worst = table.loc[table["deviation"].idxmax()]
    print(f"\nLargest: {worst['deviation']:.1e} for {worst['family']}, {worst['method']}, "
          f"d = {worst['dim']}, scale {worst['scale']}")


if __name__ == "__main__":
    main()
