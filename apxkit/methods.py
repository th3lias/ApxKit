"""
Approximation methods: everything between a function and its approximation.

A *method* is a description that can be written down in one line, for example ::

    Regression(LeastSquares(), UniformPoints(), Legendre())

``method.prepare(dim, scale, ...)`` does all the work that does not depend on the function. The
result tells at which ``points`` the functions have to be evaluated, and turns function values
into an :class:`Approximation`::

    prepared = method.prepare(dim=10, scale=3, seed=42, backend=Backend.create())
    approximation = prepared.fit(f(prepared.points))
    approximation(x)

There are two kinds of methods. :class:`Smolyak` interpolates on a sparse grid. A
:class:`Regression` samples a function at random points and combines

* the distribution of the ``points`` and their number (``samples``),
* a ``basis`` and a ``dictionary``, i.e. the set of basis functions that may be used,
* a ``solver`` that computes coefficients: least squares, OMP, CoSaMP, square-root LASSO.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import Tensor

from apxkit.backend import Backend
from apxkit.bases import Basis, Chebyshev
from apxkit.basis_matrix import BasisMatrix
from apxkit.index_sets import (HyperbolicCross, IndexSet, ShiftedHyperbolicCross, SmolyakSet,
                               smolyak_size)
from apxkit.points import RandomPoints
from apxkit.smolyak import SmolyakInterpolation
from apxkit.solvers import Solver


@dataclass(frozen=True, eq=False)
class Approximation:
    """
    The functions sum_k c[k, j] * phi_k for j = 1, ..., q.

    :param coefficients: the coefficients c, shape (n, q)
    :param iterations: number of iterations of the solver, 0 for direct methods
    """

    basis: Basis
    index_set: IndexSet
    coefficients: Tensor
    iterations: int
    backend: Backend

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Values at points in [0, 1]^d, shape (m, q)."""
        matrix = BasisMatrix(points, self.basis, self.index_set, self.backend)
        return self.evaluate(matrix).cpu().numpy()

    def evaluate(self, matrix: BasisMatrix) -> Tensor:
        """Values at the points of ``matrix``, which must have the same basis functions."""
        if self.coefficients.dtype == torch.float64:
            matrix = matrix.in_double_precision
        return matrix.forward(self.coefficients)


class PreparedMethod(ABC):
    """A method for a fixed dimension and scale, ready to be applied to many functions."""

    points: np.ndarray
    basis: Basis
    index_set: IndexSet

    @abstractmethod
    def fit(self, values: np.ndarray) -> Approximation:
        """
        :param values: function values at ``points``, shape (m, q) for q functions
        """


class Method(ABC):
    """Description of a method; subclasses are frozen dataclasses."""

    @abstractmethod
    def prepare(self, dim: int, scale: int, seed: int, backend: Backend) -> PreparedMethod:
        """
        :param scale: controls the effort; the meaning depends on the method, but all methods
            with default settings use a multiple of the sparse grid size of that scale
        :param seed: determines the random points
        """


# -- Smolyak --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Smolyak(Method):
    """Interpolation on the Clenshaw-Curtis sparse grid; always in double precision."""

    def prepare(self, dim: int, scale: int, seed: int, backend: Backend) -> PreparedMethod:
        return _PreparedSmolyak(dim, scale, backend)


class _PreparedSmolyak(PreparedMethod):
    basis = Chebyshev()

    def __init__(self, dim: int, scale: int, backend: Backend):
        self._interpolation = SmolyakInterpolation(dim, scale)
        self._backend = backend
        self.points = self._interpolation.points
        self.index_set = self._interpolation.index_set

    def fit(self, values: np.ndarray) -> Approximation:
        coefficients = self._backend.tensor(self._interpolation.coefficients(values), torch.float64)
        return Approximation(self.basis, self.index_set, coefficients, 0, self._backend)


# -- regression: number of samples ----------------------------------------------------------------

class SampleRule(ABC):
    """Determines the number of samples; subclasses are frozen dataclasses."""

    @abstractmethod
    def count(self, dim: int, scale: int) -> int: ...


@dataclass(frozen=True)
class SparseGridMultiple(SampleRule):
    """``factor`` times the number of points of the sparse grid."""

    factor: float = 2.0

    def count(self, dim: int, scale: int) -> int:
        return math.ceil(self.factor * smolyak_size(dim, scale))


@dataclass(frozen=True)
class SampleTable(SampleRule):
    """Explicit sample sizes as pairs (scale, number of samples)."""

    counts: tuple[tuple[int, int], ...]

    def count(self, dim: int, scale: int) -> int:
        return dict(self.counts)[scale]


# -- regression: basis functions ------------------------------------------------------------------

class Dictionary(ABC):
    """Determines the set of basis functions; subclasses are frozen dataclasses."""

    @abstractmethod
    def index_set(self, dim: int, scale: int, basis: Basis) -> IndexSet: ...


@dataclass(frozen=True)
class SmolyakDictionary(Dictionary):
    """The basis functions of the sparse grid of scale ``scale + extra_scale``."""

    extra_scale: int = 0

    def index_set(self, dim: int, scale: int, basis: Basis) -> IndexSet:
        return SmolyakSet(dim, scale + self.extra_scale)


@dataclass(frozen=True)
class HyperbolicCrossDictionary(Dictionary):
    """The hyperbolic cross whose radius is the scale; for moderate dimension (d <= 15) only."""

    def index_set(self, dim: int, scale: int, basis: Basis) -> IndexSet:
        return HyperbolicCross(dim, scale, basis.two_sided)


@dataclass(frozen=True)
class EnlargedCrossDictionary(Dictionary):
    """
    The hyperbolic cross of radius ``radius_factor * R``, where R is the smallest radius for which
    it has at least as many functions as the sparse grid has points; for d <= 15 only.

    Beware that its size grows much faster than the radius: for d = 10 and scale 6 the cross has
    257 024 functions for the factor 1, and 52.8 million for the factor 20.
    """

    radius_factor: int = 1

    def index_set(self, dim: int, scale: int, basis: Basis) -> IndexSet:
        target = smolyak_size(dim, scale)

        def cross(radius: int) -> IndexSet:
            return HyperbolicCross(dim, radius, basis.two_sided)

        # Double the radius until the set is large enough, then bisect.
        low, high = 0, 1
        while len(cross(high)) < target:
            low, high = high, 2 * high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if len(cross(middle)) < target else (low, middle)
        return cross(self.radius_factor * high)


@dataclass(frozen=True)
class ShiftedCrossDictionary(Dictionary):
    """
    The largest set {k : (1 + k_1) * ... * (1 + k_d) <= R} with at most ``factor`` times as
    many functions as the sparse grid has points.

    Compared to the Smolyak set of the same size it contains interactions of more coordinates,
    but lower degrees.
    """

    factor: float = 1.0

    def index_set(self, dim: int, scale: int, basis: Basis) -> IndexSet:
        limit = max(1, int(self.factor * smolyak_size(dim, scale)))

        def cross(radius: int) -> IndexSet:
            return ShiftedHyperbolicCross(dim, radius, basis.two_sided)

        # Double the radius until the set is too large, then bisect.
        low = 1
        while len(cross(2 * low)) <= limit:
            low *= 2
        high = 2 * low
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if len(cross(middle)) <= limit else (low, middle)
        return cross(low)


# -- regression -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Regression(Method):
    """
    Compute coefficients from function values at random points.

    :param weighted: multiply every equation by 1 / sqrt(density of the points). Without weights
        the error is measured with respect to the distribution of the points. In high dimension
        the weights vary by many orders of magnitude, so that only a few samples count.
    """

    solver: Solver
    points: RandomPoints
    basis: Basis
    samples: SampleRule = SparseGridMultiple(2.0)
    dictionary: Dictionary = SmolyakDictionary()
    weighted: bool = False

    def prepare(self, dim: int, scale: int, seed: int, backend: Backend) -> PreparedMethod:
        return _PreparedRegression(self, dim, scale, seed, backend)


class _PreparedRegression(PreparedMethod):
    def __init__(self, method: Regression, dim: int, scale: int, seed: int, backend: Backend):
        self._solver = method.solver
        self._backend = backend
        self.basis = method.basis
        self.index_set = method.dictionary.index_set(dim, scale, method.basis)
        self.points = method.points.sample(method.samples.count(dim, scale), dim, seed)
        self._weights = None
        if method.weighted:
            weights = method.points.weights(self.points)
            # A common factor does not matter, but in high dimension single precision overflows
            # without it.
            self._weights = weights / weights.max()

    @cached_property
    def _matrix(self) -> BasisMatrix:
        return BasisMatrix(self.points, self.basis, self.index_set, self._backend, self._weights)

    def fit(self, values: np.ndarray) -> Approximation:
        if self._weights is not None:
            values = values * self._weights[:, None]
        solution = self._solver.solve(self._matrix, self._backend.tensor(values, torch.float64))
        return Approximation(self.basis, self.index_set, solution.coefficients,
                             solution.iterations, self._backend)
