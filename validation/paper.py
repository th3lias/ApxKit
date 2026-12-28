"""
Compare with the published results of arXiv:2506.24054.

Takes the stored random points and the function parameters behind
``results/final_results/low_dim/results_numerical_experiments.csv``, applies the current methods to
them and prints how much the errors deviate from the published ones::

    python -m validation.paper 5 4      # dimension 5, scale 4

The published parameters are rounded to five decimals, which limits the agreement.

Smolyak and least squares with uniform points agree to four or five digits. For Chebyshev points
the errors only agree on average, so the stored Chebyshev points are probably not the ones that
were used. Moreover, the results of the first arXiv version were computed with sqrt(density) as
weights instead of 1 / sqrt(density); compare them with ``--weights inverse``. The results of the
journal version (branch main since April 2026) have the correct weights.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apxkit import Backend, LeastSquares, Legendre, Smolyak
from apxkit.basis_matrix import BasisMatrix
from apxkit.functions import FAMILIES
from apxkit.index_sets import SmolyakSet
from apxkit.points import ChebyshevPoints

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results/final_results/low_dim/results_numerical_experiments.csv"
POINTS = ROOT / "results/final_results/used_grids"


def load_points(kind: str, dim: int, scale: int) -> np.ndarray:
    return np.load(POINTS / f"{kind}_grid_dim{dim}_scale{scale}.npz")["arr_0"]


def parse_vector(text: str) -> list[float]:
    return [float(number) for number in text.strip("[]").replace(",", " ").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dim", type=int)
    parser.add_argument("scale", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--weights", choices=["correct", "inverse"], default="correct",
                        help="weights for the Chebyshev points")
    parser.add_argument("--results", type=Path, default=RESULTS, help="published CSV file")
    arguments = parser.parse_args()
    dim, scale = arguments.dim, arguments.scale
    backend = Backend.create(arguments.device)

    published = pd.read_csv(arguments.results)
    published = published[(published["dim"] == dim) & (published["scale"] == scale)
                          & (published["f_name"] != "NOISE")]
    test_points = load_points("test", dim, scale)
    index_set = SmolyakSet(dim, scale)
    test_matrix = BasisMatrix(test_points, Legendre(), index_set, backend)

    for grid, rows in published.groupby("grid_type"):
        c, w = (np.array([parse_vector(v) for v in rows[name]]) for name in ("c", "w"))
        formulas = [FAMILIES[name].formula for name in rows["f_name"]]

        def values(x, formulas=formulas, c=c, w=w):
            return np.stack([f(x, a, b) for f, a, b in zip(formulas, c, w)], axis=1)

        if grid == "SPARSE":
            method = Smolyak().prepare(dim, scale, 0, backend)
            predictions = method.fit(values(method.points))(test_points)
        else:
            points = load_points(grid.lower(), dim, scale)
            weights = np.ones(len(points))
            if grid == "CHEBYSHEV":
                weights = ChebyshevPoints().weights(points)
                if arguments.weights == "inverse":
                    weights = 1 / weights
            matrix = BasisMatrix(points, Legendre(), index_set, backend, weights)
            samples = backend.tensor(weights[:, None] * values(points)).double()
            coefficients = LeastSquares().solve(matrix, samples).coefficients
            if coefficients.dtype != backend.dtype:
                predictions = test_matrix.in_double_precision.forward(coefficients)
            else:
                predictions = test_matrix.forward(coefficients)
            predictions = predictions.cpu().numpy()

        error = np.sqrt(np.mean((predictions - values(test_points)) ** 2, axis=0))
        old = rows["ell_2_error"].to_numpy()
        visible = old > 1e-5  # smaller errors are dominated by single precision
        error, old = error[visible], old[visible]
        ratio = error / old
        print(f"d={dim} scale={scale} {grid:9s} {len(old)} functions, "
              f"median error {np.median(old):.2e}: "
              f"new/published median {np.median(ratio):.5f}, "
              f"90% of the ratios in [{np.quantile(ratio, 0.05):.4f}, {np.quantile(ratio, 0.95):.4f}]")


if __name__ == "__main__":
    main()
