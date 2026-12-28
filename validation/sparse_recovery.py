"""
Compare with the original algorithms of https://github.com/Zeppo1994/SparseRecovery.

Both implementations get exactly the same samples of the piecewise quadratic function (Fun3)::

    git clone https://github.com/Zeppo1994/SparseRecovery ../SparseRecovery
    uv run --with tqdm python -m validation.sparse_recovery ../SparseRecovery

The original code needs tqdm. It evaluates its matrices with pykeops, which does not exist for
Windows. Here it gets an explicitly stored matrix instead, and a plain conjugate gradient method in
place of the least-squares solver from deepinv. Everything else is the original code.
"""

import argparse
import contextlib
import io
import math
import sys
import types

import numpy as np
import torch

from apxkit import (Backend, Chebyshev, ChebyshevPoints, CoSaMP, HyperbolicCrossDictionary,
                    OrthogonalMatchingPursuit, SquareRootLasso)
from apxkit.basis_matrix import BasisMatrix
from apxkit.functions import draw_functions

DIM, RADIUS, N_SAMPLES, N_ATOMS = 6, 10, 5000, 600


class DenseOperator:
    """Stand-in for a pykeops operator, called with (vector, frequencies, prefactors)."""

    def __init__(self, matrix: torch.Tensor, indices: torch.Tensor, adjoint: bool):
        self._matrix, self._adjoint = matrix, adjoint
        self._radix = (RADIUS + 1) ** torch.arange(DIM, device=matrix.device)
        self._codes, self._order = torch.sort(self._encode(indices))

    def _encode(self, indices: torch.Tensor) -> torch.Tensor:
        """One number per index (CUDA has no matrix products of integers)."""
        return (indices.long() * self._radix).sum(dim=1)

    def __call__(self, x, frequencies=None, prefactors=None):
        matrix = self._matrix
        if frequencies is not None and len(frequencies) != matrix.shape[1]:
            codes = self._encode(frequencies)
            matrix = matrix[:, self._order[torch.searchsorted(self._codes, codes)]]
        return matrix.T @ x if self._adjoint else matrix @ x


def least_squares(A, AT, b, init, gamma, tol, max_iter, **_):
    """Minimise |A x - b|^2 + |x|^2 / gamma, like the function of the same name in deepinv."""
    x, rhs = init.clone(), AT(b)
    r = rhs - AT(A(x)) - x / gamma
    p, norm2, target = r.clone(), r.square().sum(), tol ** 2 * rhs.square().sum()
    for _ in range(max_iter):
        if norm2 < target:
            break
        q = AT(A(p)) + p / gamma
        step = norm2 / (p * q).sum()
        x, r = x + step * p, r - step * q
        previous, norm2 = norm2, r.square().sum()
        p = r + norm2 / previous * p
    return x


def load_original(path: str, matrix: torch.Tensor, indices: torch.Tensor):
    """Import the original modules with the stand-ins."""
    for name, members in {"pykeops": (), "pykeops.torch": ("Vi", "Vj"), "deepinv": (),
                          "deepinv.optim": (), "deepinv.optim.utils": ("least_squares",)}.items():
        module = types.ModuleType(name)
        for member in members:
            setattr(module, member, None)
        sys.modules[name] = module
    sys.path.append(path)
    from algorithms import COSAMP, OMP, SQ_LASSO

    forward, adjoint = (DenseOperator(matrix, indices, a) for a in (False, True))
    for module in (OMP, COSAMP):
        module.Tchebychev_eval = lambda points, dim: forward
        module.aTchebychev_eval = lambda points, dim: adjoint
        module.normalization_Techebychev = lambda *_: matrix.square().sum(dim=0)[:, None]
    COSAMP.least_squares = least_squares
    SQ_LASSO.Tchebychev_eval = lambda *_: forward
    SQ_LASSO.aTchebychev_eval = lambda *_: adjoint
    return OMP, COSAMP, SQ_LASSO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="folder with a clone of the SparseRecovery repository")
    parser.add_argument("--device", default="auto")
    arguments = parser.parse_args()

    backend, basis = Backend.create(arguments.device), Chebyshev()
    f = draw_functions("SR_QUADRATIC", DIM, 1, seed=0)[0]
    index_set = HyperbolicCrossDictionary().index_set(DIM, RADIUS, basis)
    points = ChebyshevPoints().sample(N_SAMPLES, DIM, seed=0)
    test_points = ChebyshevPoints().sample(50_000, DIM, seed=0, purpose="test")
    matrix = BasisMatrix(points, basis, index_set, backend)
    test_matrix = BasisMatrix(test_points, basis, index_set, backend)
    values, truth = f(points)[:, None], f(test_points)[:, None]

    x, y = backend.tensor(2 * points - 1), backend.tensor(values)
    indices = backend.tensor(index_set.indices)
    omp, cosamp, lasso = load_original(arguments.path, matrix.dense(), indices)
    pairs = {
        "OMP": (OrthogonalMatchingPursuit(atoms_per_sample=1.0, max_atoms=N_ATOMS),
                lambda: omp.Tchebychev(x, y, indices, num_iters=N_ATOMS, tol=1e-6)[0]),
        "CoSaMP": (CoSaMP(), lambda: cosamp.Tchebychev(x, y, indices, sparsity=N_SAMPLES // 4,
                                                       tol=1e-4, num_iters=100)[0]),
        "rLASSO": (SquareRootLasso(), lambda: lasso.Reconstruction_Tchebychev(
            x, y, indices, tol=1e-5, restarts=11)[0]),
    }

    def error(coefficients: torch.Tensor) -> float:
        return math.sqrt(np.mean((test_matrix.forward(coefficients).cpu().numpy() - truth) ** 2))

    print(f"{'':8s}{'L2 error':>12s}{'original':>12s}{'difference of the coefficients':>34s}")
    for name, (solver, original) in pairs.items():
        ours = solver.solve(matrix, backend.tensor(values, torch.float64)).coefficients
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            theirs = original().view(-1, 1)
        difference = torch.linalg.norm(ours - theirs) / torch.linalg.norm(theirs)
        print(f"{name:8s}{error(ours):12.4e}{error(theirs):12.4e}{difference.item():34.1e}")


if __name__ == "__main__":
    main()
