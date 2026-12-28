"""
The matrix A[i, k] = phi_k(x_i) of all basis functions at all points, without storing it.

For 340 000 points and 170 000 functions (d = 10, scale 6) this matrix has 5.9e10 entries, or
235 GB in single precision. All solvers only need products with A and its transpose, and these
can be computed quickly from a much smaller matrix:

Every basis function is the product of two *factors*, i.e. of basis functions that depend on
fewer coordinates (see :mod:`apxkit.index_sets`). If F contains the values of all factors at all
points, then

    A[i, (l, r)] = F[i, l] * F[i, r],

and A consists of a few blocks in which l and r run independently. In such a block

    (A c)[i] = sum_r F[i, r] * (sum_l F[i, l] * C[l, r]),

and the inner sum is an ordinary matrix product, the operation at which GPUs (and CPUs) are
best. The cost is that of a product with a stored matrix; the memory is that of F, for a batch
of points if there is not enough for all.

Small matrices are stored after all: then a single product replaces many tiny ones.
"""

import math
from collections.abc import Iterator
from functools import cached_property

import numpy as np
import torch
from torch import Tensor

from apxkit.backend import Backend
from apxkit.bases import Basis
from apxkit.index_sets import Block, IndexSet
from apxkit.seeding import uniforms

# These constants fix the shapes of all matrix products and hence the rounding errors. They must
# not depend on the machine (e.g. on the free memory), or results would not be reproducible.
_BATCH_ENTRIES = 2 ** 27  # numbers held in memory per batch of points
_MAX_BATCH = 8192  # points per batch
_MAX_COLUMNS = 64  # right-hand sides per matrix product
_MAX_STORED = 2 ** 25  # matrices with at most this many entries are simply stored

# F is kept if it fits into this fraction of the free memory. In contrast to the constants
# above this may depend on the machine: it saves time but does not change the results.
_CACHE_FRACTION = 0.4


class BasisMatrix:
    """
    Linear map from coefficients to function values at ``points``.

    :param points: array of shape (m, d) with values in [0, 1]
    :param weights: optional factor for every row of the matrix
    """

    def __init__(self, points: np.ndarray, basis: Basis, index_set: IndexSet, backend: Backend,
                 weights: np.ndarray | None = None):
        if points.ndim != 2 or points.shape[1] != index_set.dim:
            raise ValueError(f"expected points of shape (m, {index_set.dim}), got {points.shape}")
        self.basis = basis
        self.index_set = index_set
        self.backend = backend
        self.shape = (len(points), len(index_set))
        self.cache = {}  # what a solver wants to keep; it is freed together with the matrix

        self._points = points
        self._weights = np.ones(len(points)) if weights is None else weights
        self._blocks = index_set.decomposition.blocks
        self._products = [tuple(backend.tensor(part, torch.int64) for part in table)
                          for table in index_set.decomposition.products]

        n_factors = index_set.decomposition.n_factors
        largest_minor = max(min(block.n_left, block.n_right) for block in self._blocks)
        batch = _BATCH_ENTRIES // (n_factors + _MAX_COLUMNS * largest_minor)
        self._batch = max(64, min(_MAX_BATCH, batch))
        self._keep_factors = (len(points) * n_factors * backend.dtype.itemsize
                              <= _CACHE_FRACTION * backend.free_memory)
        self._kept: dict[int, tuple[Tensor, Tensor]] = {}

    @property
    def dtype(self) -> torch.dtype:
        return self.backend.dtype

    # -- products ----------------------------------------------------------------------------

    def forward(self, coefficients: Tensor) -> Tensor:
        """A @ C for C of shape (n, q)."""
        if self._stored is not None:
            return self._stored @ coefficients
        values = coefficients.new_zeros(self.shape[0], coefficients.shape[1])
        for rows, factors, scale in self._batches():
            for columns in _column_ranges(coefficients):
                for block in self._blocks:
                    major, minor = _roles(block, factors)
                    c = coefficients[block.start:block.stop, columns]
                    inner = major.T @ c.reshape(len(major), -1)
                    inner = inner.view(inner.shape[0], len(minor), -1)
                    values[rows, columns] += torch.einsum("ri,irq->iq", minor, inner)
            values[rows] *= scale[:, None]
        return values

    def adjoint(self, values: Tensor) -> Tensor:
        """A.T @ Y for Y of shape (m, q)."""
        if self._stored is not None:
            return self._stored.T @ values
        return self._adjoint(values, squared=False)

    @cached_property
    def column_norms(self) -> Tensor:
        """Euclidean norms of the columns of A, shape (n, 1)."""
        ones = torch.ones(self.shape[0], 1, dtype=self.backend.dtype, device=self.backend.device)
        return self._adjoint(ones, squared=True).sqrt()

    def columns(self, positions: Tensor) -> Tensor:
        """The columns A[:, positions] as a dense matrix, for a few positions."""
        if self._stored is not None:
            return self._stored[:, positions]
        # Only a few coordinates matter, so this is much faster than to evaluate all factors.
        indices = self.index_set.indices[positions.cpu().numpy()]
        axes = np.flatnonzero(indices.any(axis=0))
        table, scale = self._one_dimensional_all
        selected = self.backend.tensor(indices[:, axes], torch.int64)
        axes = self.backend.tensor(axes, torch.int64)
        return (table[selected, axes].prod(dim=1) * scale).T

    def dense(self) -> Tensor:
        """The full matrix; only for small problems."""
        first, second = self._factor_numbers
        return torch.cat([(factors[first] * factors[second] * scale).T
                          for _, factors, scale in self._batches()])

    @cached_property
    def norm(self) -> float:
        """Largest singular value of A, computed by power iteration."""
        start = uniforms((self.shape[1], 1), 0, "power iteration")
        x, previous = self.backend.tensor(start), 0.0
        for _ in range(200):
            x = self.adjoint(self.forward(x / torch.linalg.vector_norm(x)))
            current = torch.linalg.vector_norm(x).item()
            if abs(current - previous) <= 1e-4 * current:
                break
            previous = current
        return math.sqrt(current)

    @cached_property
    def in_double_precision(self) -> "BasisMatrix":
        """The same matrix, evaluated in double precision."""
        if self.backend.dtype == torch.float64:
            return self
        backend = Backend(self.backend.device, torch.float64)
        return BasisMatrix(self._points, self.basis, self.index_set, backend, self._weights)

    def gram(self, factor: Tensor | None = None) -> Tensor:
        """
        The matrix A.T @ A; needs memory for n^2 numbers.

        :param factor: lower triangular matrix L; if given, A is replaced by A L^{-T}
        """
        first, second = self._factor_numbers
        gram = torch.zeros(self.shape[1], self.shape[1], dtype=self.backend.dtype,
                           device=self.backend.device)
        for _, factors, scale in self._batches():
            for part, part_scale in zip(factors.split(1024, dim=1), scale.split(1024)):
                dense = part[first] * part[second] * part_scale
                if factor is not None:
                    dense = torch.linalg.solve_triangular(factor, dense, upper=False)
                gram.addmm_(dense, dense.T)
        return gram

    # -- internals ---------------------------------------------------------------------------

    @cached_property
    def _stored(self) -> Tensor | None:
        return self.dense() if math.prod(self.shape) <= _MAX_STORED else None

    @cached_property
    def _factor_numbers(self) -> list[Tensor]:
        return [self.backend.tensor(part, torch.int64) for part in self.index_set.factors]

    def _adjoint(self, values: Tensor, squared: bool) -> Tensor:
        result = values.new_zeros(self.shape[1], values.shape[1])
        for rows, factors, scale in self._batches():
            if squared:
                factors, scale = factors.square(), scale.square()
            for columns in _column_ranges(values):
                y = values[rows, columns] * scale[:, None]
                for block in self._blocks:
                    major, minor = _roles(block, factors)
                    inner = torch.einsum("ri,iq->irq", minor, y).reshape(len(y), -1)
                    result[block.start:block.stop, columns] += \
                        (major @ inner).view(block.stop - block.start, -1)
        return result

    def _batches(self) -> Iterator[tuple[slice, Tensor, Tensor]]:
        """For every batch of points: the (transposed) matrix F, and a factor for every point."""
        for start in range(0, self.shape[0], self._batch):
            rows = slice(start, min(start + self._batch, self.shape[0]))
            batch = self._kept.get(start)
            if batch is None:
                batch = self._evaluate_factors(rows)
                if self._keep_factors:
                    self._kept[start] = batch
            yield rows, *batch

    def _evaluate_factors(self, rows: slice) -> tuple[Tensor, Tensor]:
        table, scale = self._one_dimensional(rows)
        n_points, decomposition = len(scale), self.index_set.decomposition
        factors = torch.empty(decomposition.n_factors, n_points, dtype=self.dtype,
                              device=self.backend.device)
        factors[0] = 1
        n_done = 1 + self.index_set.dim * (decomposition.n_degrees - 1)
        factors[1:n_done] = table[1:].transpose(0, 1).reshape(n_done - 1, n_points)
        for first, second in self._products:
            torch.mul(factors[first], factors[second],
                      out=factors[n_done:n_done + len(first)])
            n_done += len(first)
        return factors, scale

    @cached_property
    def _one_dimensional_all(self) -> tuple[Tensor, Tensor]:
        parts = [self._one_dimensional(slice(start, start + self._batch))
                 for start in range(0, self.shape[0], self._batch)]
        return (torch.cat([table for table, _ in parts], dim=2),
                torch.cat([scale for _, scale in parts]))

    def _one_dimensional(self, rows: slice) -> tuple[Tensor, Tensor]:
        """
        Values of all one-dimensional functions, shape (degrees, dim, points). They are divided
        by phi_0, so that only non-zero indices matter; the scale makes up for this.
        """
        # Evaluated in double precision, then rounded.
        x = self.backend.tensor(self._points[rows].T, torch.float64)
        table = self.basis.evaluate(x, self.index_set.decomposition.n_degrees)
        scale = table[0].prod(dim=0) * self.backend.tensor(self._weights[rows], torch.float64)
        return (table / table[:1]).to(self.dtype), scale.to(self.dtype)


def _roles(block: Block, factors: Tensor) -> tuple[Tensor, Tensor]:
    """The side with more (major) factors is summed first, by a matrix product."""
    left, right = factors[block.left], factors[block.right]
    return (left, right) if block.left_major else (right, left)


def _column_ranges(matrix: Tensor) -> list[slice]:
    n_columns = matrix.shape[1]
    return [slice(i, min(i + _MAX_COLUMNS, n_columns)) for i in range(0, n_columns, _MAX_COLUMNS)]
