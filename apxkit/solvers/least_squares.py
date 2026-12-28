"""Least squares: minimise ||A c - b||_2 over all coefficients."""

import logging
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix
from apxkit.seeding import uniforms
from apxkit.solvers.base import Progress, Solution, Solver

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LeastSquares(Solver):
    """
    Least squares, by one of three methods. All of them give the same solution.

    1. Small systems: a QR factorisation in double precision, as in the direct solvers of LAPACK
       (``lstsq``).
    2. Large systems: the conjugate gradient method in the precision of the matrix. It only needs
       products with A and its transpose, so A is never stored. The number of iterations grows with
       the condition number of A but not with its size. Use the Legendre basis: it spans the same
       polynomials as the Chebyshev basis and is much better conditioned.
    3. If the iteration converges too slowly and there is enough memory: a QR factorisation in
       double precision that does not store Q, see :class:`CholeskyQR`. This matters for uniform
       points in low dimension and for weighted least squares in high dimension.

    If there are fewer samples than functions, the solution with the smallest norm is computed.

    For uniform points in dimension 2 the condition number explodes. With scale 9 it exceeds 1e16,
    and the solution depends on how rounding errors are treated, no matter which solver is used.

    :param tolerance: stop when ||A^T r|| <= tolerance * ||A|| * ||r|| for the residual r, i.e.
        when the error of the iteration is negligible compared to the approximation error
    :param max_iterations: limit for the iteration
    :param patience: iterations after which method 3 is used instead, if possible
    :param direct: use method 1 if A has at most this many entries
    :param never_factorise: do not use method 3 for more functions than this. For n functions it
        needs 16 n^2 bytes, e.g. 6.4 GB for n = 20 000.
    """

    tolerance: float = 1e-6
    max_iterations: int = 2000
    patience: int = 300
    direct: int = 2 ** 25
    never_factorise: int = 20000

    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        m, n = matrix.shape
        if m * n <= self.direct:
            return _factorise(matrix, HouseholderQR).solve(b)

        can_factorise = n <= min(m, self.never_factorise)
        limit = min(self.patience, self.max_iterations) if can_factorise else self.max_iterations
        rounded = b.to(matrix.dtype)
        solution = conjugate_gradients(matrix, rounded, self.tolerance, limit)
        if can_factorise and not solution.converged:
            n_iterations, factorisation = solution.iterations, _factorise(matrix, CholeskyQR)
            if factorisation.is_accurate:
                solution = factorisation.solve(b)
            else:  # the iteration at least does not amplify rounding errors
                solution = conjugate_gradients(matrix, rounded, self.tolerance,
                                               self.max_iterations)
            solution = replace(solution, iterations=n_iterations + solution.iterations)
        if not solution.converged:
            log.warning("least squares stopped after %d iterations without convergence",
                        solution.iterations)
        return solution


def conjugate_gradients(matrix: BasisMatrix, b: Tensor, tolerance: float,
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


class HouseholderQR:
    """
    The factorisation A = Q R in double precision with orthonormal Q, for small matrices.

    If A is numerically singular, singular values below eps * max(m, n) times the largest one are
    treated as zero, like in ``numpy.linalg.lstsq``.
    """

    def __init__(self, matrix: BasisMatrix):
        dense = matrix.in_double_precision.dense()
        self._underdetermined = dense.shape[0] < dense.shape[1]
        self._q, self._r = torch.linalg.qr(dense.mT if self._underdetermined else dense)
        self._pseudoinverse = None
        diagonal = self._r.diagonal().abs()
        if diagonal.min() <= torch.finfo(dense.dtype).eps * max(dense.shape) * diagonal.max():
            log.warning("the matrix with %d x %d entries is numerically singular", *matrix.shape)
            u, singular_values, v = torch.linalg.svd(self._r.cpu())  # on the GPU this is slow
            rank = int((singular_values > torch.finfo(dense.dtype).eps * max(dense.shape)
                        * singular_values[0]).sum())
            inverse = (v[:rank].mT / singular_values[:rank]) @ u[:, :rank].mT
            self._pseudoinverse = inverse.to(dense.device)

    def solve(self, b: Tensor) -> Solution:
        if self._underdetermined:  # A^T = Q R
            c = self._q @ self._divide_by_r(b, transposed=True)
        else:
            c = self._divide_by_r(self._q.mT @ b, transposed=False)
        return Solution(c, 0)

    def _divide_by_r(self, y: Tensor, transposed: bool) -> Tensor:
        if self._pseudoinverse is not None:
            return (self._pseudoinverse.mT if transposed else self._pseudoinverse) @ y
        r = self._r.mT if transposed else self._r
        return torch.linalg.solve_triangular(r, y, upper=not transposed)


class CholeskyQR:
    """
    The factorisation A = Q R in double precision with orthonormal Q, which is not stored.

    The Cholesky factorisation A^T A = R^T R gives a first approximation. If A is badly conditioned,
    the columns of Q = A R^{-1} are far from orthonormal, and the same is done with Q instead of A
    (T. Fukaya et al., SIAM J. Sci. Comput. 42, 2020).

    :ivar defect: estimate for the norm of I - Q^T Q
    """

    _GOOD_DEFECT = 0.1  # then every step of the refinement gives at least one digit
    _MAX_PASSES = 4
    _MAX_STEPS = 20

    def __init__(self, matrix: BasisMatrix):
        self._matrix = matrix.in_double_precision
        self._factor = self._cholesky(None)  # lower triangular, R^T
        self.defect = self._estimate_defect()
        for _ in range(self._MAX_PASSES - 1):
            if self.is_accurate:
                return
            correction = self._cholesky(self._factor)
            for rows in self._factor.split(1024):  # in place, to save memory
                rows.copy_(rows @ correction)
            del correction
            self.defect = self._estimate_defect()
        if not self.is_accurate:
            log.warning("the matrix with %d x %d entries is numerically singular", *matrix.shape)

    @property
    def is_accurate(self) -> bool:
        """False if A is numerically singular; :meth:`solve` must not be used then."""
        return self.defect <= self._GOOD_DEFECT

    def _cholesky(self, factor: Tensor | None) -> Tensor:
        """Lower triangular L with L L^T = Q^T Q for Q = A factor^{-T}, or Q = A without factor."""
        # A tiny shift keeps the factorisation from breaking down for singular matrices.
        shift = torch.finfo(torch.float64).eps
        while True:
            gram = self._matrix.gram(factor)
            gram.diagonal().add_(shift * gram.trace())
            failed = torch.zeros((), dtype=torch.int32, device=gram.device)
            torch.linalg.cholesky_ex(gram, out=(gram, failed))  # in place, to save memory
            if not failed:
                return gram
            shift *= 100

    def solve(self, b: Tensor) -> Solution:
        """
        Least squares by c = R^{-1} Q^T b and iterative refinement.

        Every step reduces the error by the factor ``defect``, until only rounding errors are left.
        Then the steps do not get smaller any more. Such steps are not carried out, so that the
        rounding errors cannot accumulate.
        """
        c, residual, n_steps = b.new_zeros(self._matrix.shape[1], b.shape[1]), b, 0
        previous = torch.full((b.shape[1],), torch.inf, dtype=torch.float64, device=b.device)
        while n_steps < self._MAX_STEPS:
            step = self._adjoint(residual)
            size = _norms(step)
            useful = size < previous / 2
            if not torch.any(useful):
                break
            c += self._to_coefficients(step * useful)
            residual = b - self._matrix.forward(c)
            previous = torch.where(useful, size, 0)
            n_steps += 1
        return Solution(c, n_steps)

    def _to_coefficients(self, z: Tensor) -> Tensor:
        """R^{-1} z"""
        return torch.linalg.solve_triangular(self._factor.mT, z, upper=True)

    def _adjoint(self, values: Tensor) -> Tensor:
        """Q^T values"""
        return torch.linalg.solve_triangular(self._factor, self._matrix.adjoint(values), upper=False)

    def _estimate_defect(self) -> float:
        """A few steps of the power iteration for I - Q^T Q."""
        x = self._matrix.backend.tensor(uniforms((self._matrix.shape[1], 4), 0, "defect") - 0.5)
        growth = 0.0
        for _ in range(5):
            x = x / _norms(x).clamp_min(torch.finfo(x.dtype).tiny)
            x = x - self._adjoint(self._matrix.forward(self._to_coefficients(x)))
            growth = _norms(x).max().item()
        return growth


def _factorise(matrix: BasisMatrix, method: type) -> HouseholderQR | CholeskyQR:
    """Keeps the factorisation as long as the matrix, which is used for many functions in a row."""
    if method not in matrix.cache:
        matrix.cache[method] = method(matrix)
    return matrix.cache[method]


def _norms(columns: Tensor) -> Tensor:
    # In double precision, since the squares can overflow: in high dimension the weights of
    # weighted least squares become as large as 1e9.
    return torch.linalg.vector_norm(columns, dim=0, dtype=torch.float64)


def _divide(a: Tensor, b: Tensor) -> Tensor:
    """a / b, and 0 where b = 0 (columns that are already solved exactly)."""
    return torch.where(b > 0, a / torch.where(b > 0, b, 1), 0)
