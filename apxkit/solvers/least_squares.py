"""Least squares: minimise ||A c - b||_2 over all coefficients."""

import logging
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix
from apxkit.solvers.base import Progress, Solution, Solver

log = logging.getLogger(__name__)

_FACTORISED_TOLERANCE = 1e-12  # with a factorisation every digit costs almost nothing


@dataclass(frozen=True)
class LeastSquares(Solver):
    """
    Least squares by the conjugate gradient method.

    Conjugate gradients only need products with A and its transpose, so A is never stored. The
    number of iterations grows with the condition number of A but not with its size. Use the
    Legendre basis: it spans the same polynomials as the Chebyshev basis and is much better
    conditioned.

    If a system is small or if the iteration converges too slowly, a Cholesky factorisation in
    double precision is used as preconditioner. Then a few iterations give the solution to
    (almost) double precision, no matter how the matrix is conditioned. This matters for uniform
    points in low dimension and for weighted least squares in high dimension.

    :param tolerance: stop when ||A^T r|| <= tolerance * ||A|| * ||r|| for the residual r, i.e.
        when the error of the iteration is negligible compared to the approximation error
    :param max_iterations: limit for the plain iteration
    :param patience: iterations after which the factorisation is used instead, if possible
    :param always_factorise: factorise immediately if there are at most this many functions
    :param never_factorise: do not factorise if there are more functions than this. The
        factorisation of n functions needs 16 n^2 bytes, e.g. 3.6 GB for n = 15 000.
    """

    tolerance: float = 1e-6
    max_iterations: int = 2000
    patience: int = 300
    always_factorise: int = 2000
    never_factorise: int = 15000

    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        n = matrix.shape[1]
        n_plain = 0
        if n > self.always_factorise:
            can_factorise = n <= self.never_factorise
            limit = min(self.patience, self.max_iterations) if can_factorise else self.max_iterations
            solution = conjugate_gradients(matrix, b.to(matrix.dtype), self.tolerance, limit)
            if not solution.converged and not can_factorise:
                log.warning("least squares stopped after %d iterations without convergence", limit)
            if solution.converged or not can_factorise:
                return solution
            n_plain = limit

        whitened = _whiten(matrix)
        solution = conjugate_gradients(whitened, b, _FACTORISED_TOLERANCE, self.max_iterations)
        coefficients = whitened.to_coefficients(solution.coefficients)
        return Solution(coefficients, n_plain + solution.iterations)


def conjugate_gradients(matrix: "BasisMatrix | WhitenedMatrix", b: Tensor, tolerance: float,
                        max_iterations: int, start: Tensor | None = None,
                        support: Tensor | None = None) -> Solution:
    """
    Conjugate gradients for the normal equations A^T A c = A^T b (the CGLS method).

    Every function is finished individually. This is essential: once the limit of the precision
    is reached, further iterations accumulate rounding errors and the solution gets worse again.

    :param start: initial coefficients, by default zero
    :param support: boolean mask of shape (n, q); all other coefficients are kept at zero
    """
    def gradient(residual: Tensor) -> Tensor:
        g = matrix.adjoint(residual)
        return g if support is None else g * support

    x = b.new_zeros(matrix.shape[1], b.shape[1]) if start is None else start.clone()
    r = b.clone() if start is None else b - matrix.forward(x)
    s = gradient(r)
    p = s.clone()
    s_norm = _norms(s)
    eps = torch.finfo(b.dtype).eps
    round_off = eps * _norms(b)
    matrix_norm = 0.0  # lower bound for ||A||, improves during the iteration
    active = s_norm > 0
    best, since_best = torch.full_like(s_norm, torch.inf), torch.zeros_like(s_norm)

    iteration, progress = 0, Progress("conjugate gradients")
    while iteration < max_iterations and torch.any(active):
        progress.update(iteration, int(active.sum()))
        iteration += 1
        q = matrix.forward(p)
        q_norm = _norms(q)
        matrix_norm = max(matrix_norm, _divide(q_norm, _norms(p)).max().item())
        step = (_divide(s_norm, q_norm).square() * active).to(b.dtype)
        x += step * p
        r -= step * q

        s = gradient(r)
        previous, s_norm = s_norm, _norms(s)
        # The angle between the residual and the range of A; it is 90 degrees at the solution.
        cosine = s_norm / (matrix_norm * torch.maximum(_norms(r), round_off / tolerance))
        since_best = torch.where(cosine < best, 0, since_best + 1)
        best = torch.minimum(cosine, best)
        stagnates = (best <= max(10 * tolerance, 100 * eps)) & (since_best >= 10)
        active &= ~(cosine <= tolerance) & ~stagnates
        p = s + _divide(s_norm, previous).square().to(b.dtype) * p
    return Solution(x, iteration, not torch.any(active))


class WhitenedMatrix:
    """
    The matrix A R^{-1} for the Cholesky factorisation A^T A = R^T R, in double precision.

    Its columns are orthonormal up to rounding errors, which are what the iteration removes.
    """

    def __init__(self, matrix: BasisMatrix):
        self.shape = matrix.shape
        self._matrix = matrix.in_double_precision
        gram = self._matrix.gram()
        # A tiny shift keeps the factorisation from breaking down for singular matrices.
        shift = torch.finfo(gram.dtype).eps * gram.trace()
        gram.diagonal().add_(shift)
        factor, failed = torch.linalg.cholesky_ex(gram)
        while failed:
            shift = 100 * shift
            gram.diagonal().add_(shift)
            factor, failed = torch.linalg.cholesky_ex(gram)
        self._factor = factor  # lower triangular, R^T

    def to_coefficients(self, z: Tensor) -> Tensor:
        return torch.linalg.solve_triangular(self._factor.mT, z, upper=True)

    def forward(self, z: Tensor) -> Tensor:
        return self._matrix.forward(self.to_coefficients(z))

    def adjoint(self, values: Tensor) -> Tensor:
        return torch.linalg.solve_triangular(self._factor, self._matrix.adjoint(values), upper=False)


@lru_cache(maxsize=1)
def _whiten(matrix: BasisMatrix) -> WhitenedMatrix:
    """Keeps the last factorisation, since a matrix is used for many functions in a row."""
    return WhitenedMatrix(matrix)


def _norms(columns: Tensor) -> Tensor:
    # In double precision, since the squares can overflow: in high dimension the weights of
    # weighted least squares become as large as 1e9.
    return torch.linalg.vector_norm(columns, dim=0, dtype=torch.float64)


def _divide(a: Tensor, b: Tensor) -> Tensor:
    """a / b, and 0 where b = 0 (columns that are already solved exactly)."""
    return torch.where(b > 0, a / torch.where(b > 0, b, 1), 0)
