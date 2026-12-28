"""Common interface of all solvers."""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Solution:
    """
    Coefficients of shape (n, q) and the number of iterations that were needed.

    The precision of the coefficients reflects how accurate they are.
    """

    coefficients: Tensor
    iterations: int
    converged: bool = True


@dataclass(frozen=True)
class Solver(ABC):
    """
    Computes coefficients c with A c = b, approximately, for many right-hand sides at once.

    A solver is a plain description of a method and its parameters. It has no state, so one
    solver can be used for any number of problems.
    """

    def solve(self, matrix: BasisMatrix, values: Tensor) -> Solution:
        """:param values: function values b in double precision, one column per function"""
        # All solvers are invariant under scaling of b up to their tolerances. Normalising b
        # gives these tolerances the same meaning for every function.
        scale = torch.linalg.vector_norm(values, dim=0)
        scale = torch.where(scale > 0, scale, 1)
        solution = self._solve_normalised(matrix, values / scale)
        coefficients = solution.coefficients * scale.to(solution.coefficients.dtype)
        return Solution(coefficients, solution.iterations)

    @abstractmethod
    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        """Solve for right-hand sides of norm one (or zero)."""


class Progress:
    """Sign of life of a long computation: logs the current state once per minute."""

    def __init__(self, name: str):
        self._name, self._last = name, time.monotonic()

    def update(self, iteration: int, n_active: int) -> None:
        if time.monotonic() - self._last > 60:
            self._last = time.monotonic()
            log.info("    %s: iteration %d, %d functions left", self._name, iteration, n_active)
