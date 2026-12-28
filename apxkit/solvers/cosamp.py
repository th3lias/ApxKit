"""Compressive sampling matching pursuit (CoSaMP)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix
from apxkit.solvers.base import Progress, Solution, Solver
from apxkit.solvers.least_squares import conjugate_gradients


@dataclass(frozen=True)
class CoSaMP(Solver):
    """
    Iterative sparse approximation with a prescribed number s of non-zero coefficients.

    In every step the 2 s basis functions that correlate most with the residual are added to the
    current ones, the coefficients are fitted by least squares, and the s largest are kept.

    Follows ``algorithms/COSAMP.py`` of https://github.com/Zeppo1994/SparseRecovery. The method
    need not converge, so the iterate with the smallest residual is returned, and a function is
    finished when its smallest residual has not improved for a while.

    :param sparsity_per_sample: s as a fraction of the number of samples
    :param tolerance: relative decrease of the residual norm that counts as an improvement
    :param patience: give up after this many iterations without improvement
    :param fit_tolerance, fit_iterations: accuracy of the least-squares fits
    """

    sparsity_per_sample: float = 0.25
    max_sparsity: int = 20000
    tolerance: float = 1e-3
    patience: int = 3
    max_iterations: int = 100
    fit_tolerance: float = 1e-5
    fit_iterations: int = 200

    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        b = b.to(matrix.dtype)
        m, n = matrix.shape
        sparsity = min(max(1, int(self.sparsity_per_sample * m)), self.max_sparsity, n)
        best = b.new_zeros(n, b.shape[1])
        best_norm = torch.linalg.vector_norm(b, dim=0)
        waiting = torch.zeros(b.shape[1], dtype=torch.int64, device=b.device)

        active = torch.arange(b.shape[1], device=b.device)  # functions that are not finished
        x, residual, iteration, progress = best, b, 0, Progress("CoSaMP")
        while len(active) and iteration < self.max_iterations:
            progress.update(iteration, len(active))
            iteration += 1
            correlation = (matrix.adjoint(residual) / matrix.column_norms).abs_()
            candidates = _largest(correlation, min(2 * sparsity, n)) | (x != 0)
            x = conjugate_gradients(matrix, b[:, active], self.fit_tolerance, self.fit_iterations,
                                    start=x, support=candidates).coefficients
            x = x * _largest(x.abs(), sparsity)
            residual = b[:, active] - matrix.forward(x)

            norm = torch.linalg.vector_norm(residual, dim=0)
            improved = norm < (1 - self.tolerance) * best_norm[active]
            waiting[active] = torch.where(improved, 0, waiting[active] + 1)
            better = norm < best_norm[active]
            best[:, active[better]] = x[:, better]
            best_norm[active[better]] = norm[better]

            unfinished = waiting[active] < self.patience
            active, x, residual = active[unfinished], x[:, unfinished], residual[:, unfinished]
        return Solution(best, iteration)


def _largest(values: Tensor, count: int) -> Tensor:
    """Mask of the ``count`` largest entries in every column."""
    mask = torch.zeros_like(values, dtype=torch.bool)
    return mask.scatter_(0, values.topk(count, dim=0).indices, True)
