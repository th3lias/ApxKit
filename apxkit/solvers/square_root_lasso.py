"""Square-root LASSO (also called rLASSO), solved by a restarted primal-dual method."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix
from apxkit.solvers.base import Progress, Solution, Solver


@dataclass(frozen=True)
class SquareRootLasso(Solver):
    """
    Minimise ||A c - b||_2 / sqrt(m) + lambda / sqrt(m) * ||c||_1.

    In contrast to the usual LASSO the norm of the residual is not squared; the regularisation
    parameter then does not depend on the size of the noise or of the approximation error.

    Follows ``algorithms/SQ_LASSO.py`` and ``algorithms/PD_algorithms.py`` of
    https://github.com/Zeppo1994/SparseRecovery: the primal-dual hybrid gradient method is
    restarted with a target accuracy that decreases by the factor e every time.

    :param regularisation: the parameter lambda
    :param restarts: number of restarts, i.e. the final accuracy is about exp(-restarts)
    :param tolerance: do not aim for a smaller duality gap than this
    :param max_iterations: limit for the total number of iterations; the theoretical limits of
        the last restarts are very large and only matter for functions that converge slowly
    :param sharpness, sharpness_exponent: assumed growth alpha * dist^beta of the objective
        around its minimiser; determines the step sizes and the number of iterations
    """

    regularisation: float = 1.0
    restarts: int = 11
    tolerance: float = 1e-5
    max_iterations: int = 2500
    sharpness: float = 0.3
    sharpness_exponent: float = 3.0

    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        problem = _Problem(matrix, b.to(matrix.dtype), self.regularisation)
        alpha = self.sharpness * problem.norm
        x, y = b.new_zeros(matrix.shape[1], b.shape[1], dtype=matrix.dtype), torch.zeros_like(problem.b)
        objective = torch.full((b.shape[1],), math.inf, dtype=matrix.dtype, device=b.device)

        progress = Progress("rLASSO")
        target, n_iterations = 1.0, 0  # the objective at zero is ||b|| = 1
        for _ in range(self.restarts):
            if target < self.tolerance or n_iterations >= self.max_iterations:
                break
            radius = (2 * target / alpha) ** (1 / self.sharpness_exponent)
            target /= math.e
            limit = min(math.ceil(2 * radius * problem.norm / target),
                        self.max_iterations - n_iterations)
            new_x, new_y, new_objective, used = problem.primal_dual(
                x, y, radius, limit, target, progress)
            n_iterations += used
            better = new_objective < objective
            x, y = torch.where(better, new_x, x), torch.where(better, new_y, y)
            objective = torch.where(better, new_objective, objective)
        # Undo the scaling of the matrix by 1 / sqrt(m).
        return Solution(x / math.sqrt(matrix.shape[0]), n_iterations)


class _Problem:
    """The scaled problem min_x ||K x - b|| + lam * ||x||_1 with K = A / sqrt(m)."""

    def __init__(self, matrix: BasisMatrix, b: Tensor, regularisation: float):
        self._matrix = matrix
        self._scale = 1 / math.sqrt(matrix.shape[0])
        self.b = b
        self.lam = regularisation * self._scale
        self.norm = matrix.norm * self._scale

    def primal_dual(self, x: Tensor, y: Tensor, radius: float, limit: int, target: float,
                    progress: Progress):
        """At most ``limit`` steps of the method, or until the duality gap is below ``target``."""
        tau, sigma = 0.99 / self.norm * radius, 0.99 / self.norm / radius
        k_x, kt_y = self._matrix.forward(x) * self._scale, self._matrix.adjoint(y) * self._scale
        objective, step = None, 0
        for step in range(1, limit + 1):
            x = torch.nn.functional.softshrink(x - tau * kt_y, tau * self.lam)
            k_x_old, k_x = k_x, self._matrix.forward(x) * self._scale
            y = y + sigma * (2 * k_x - k_x_old - self.b)
            y = y / torch.linalg.vector_norm(y, dim=0).clamp_min(1)
            kt_y = self._matrix.adjoint(y) * self._scale

            objective = (torch.linalg.vector_norm(k_x - self.b, dim=0)
                         + self.lam * x.abs().sum(dim=0))
            # Scaling y such that |K^T y| <= lam makes it feasible for the dual problem.
            feasible = (self.lam / kt_y.abs().amax(dim=0)).clamp_max(1)
            dual_objective = -feasible * (y * self.b).sum(dim=0)
            unfinished = objective - dual_objective >= target
            progress.update(step, int(unfinished.sum()))
            if not torch.any(unfinished):
                break
        return x, y, objective, step
