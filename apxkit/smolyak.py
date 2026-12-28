"""
Smolyak's algorithm: polynomial interpolation on Clenshaw-Curtis sparse grids.

The one-dimensional points are nested and can be numbered like the polynomials: point j appears
on the same level as the Chebyshev polynomial of degree j. The points of the sparse grid are
then indexed by the same :class:`~apxkit.index_sets.SmolyakSet` as the basis functions, and
interpolation means solving the square system

    sum_k  T_{k_1}(x_{j_1}) * ... * T_{k_d}(x_{j_d}) * c_k = f(x_j).

This can be done exactly and one coordinate at a time. Factorise the one-dimensional matrix
V = [T_k(x_j)] = L U with L (U) block lower (upper) triangular with respect to the levels. Since
the index set is downward closed, the inverse of the large matrix is obtained by applying
L^{-1} along every coordinate and then U^{-1} along every coordinate, restricted to the set.
"""

from functools import lru_cache

import numpy as np
import scipy.sparse
import torch

from apxkit.bases import Chebyshev
from apxkit.index_sets import SmolyakSet, smolyak_level
from apxkit.seeding import uniforms


def clenshaw_curtis_points(scale: int) -> np.ndarray:
    """The 2^scale + 1 one-dimensional points in [0, 1], ordered by level."""
    angles = [0.5, 0.0, 1.0]
    for level in range(2, scale + 1):
        angles += [j / 2 ** level for j in range(1, 2 ** level, 2)]
    x = (1 - np.cos(np.pi * np.array(angles[:2 ** scale + 1 if scale else 1]))) / 2
    x[0] = 0.5
    return x


class SmolyakInterpolation:
    """Interpolation operator for one dimension and scale."""

    def __init__(self, dim: int, scale: int):
        self.index_set = SmolyakSet(dim, scale)
        self.points = clenshaw_curtis_points(scale)[self.index_set.indices]
        lower, upper = _inverse_block_lu(scale)
        self._sweeps = _sweeps(self.index_set, lower) + _sweeps(self.index_set, upper)

    def coefficients(self, values: np.ndarray) -> np.ndarray:
        """
        Coefficients of the interpolating polynomial in the :class:`~apxkit.bases.Chebyshev` basis.

        :param values: function values at ``self.points``, shape (n, q)
        """
        for sweep in self._sweeps:
            values = sweep @ values
        return values


@lru_cache
def _inverse_block_lu(scale: int) -> tuple[np.ndarray, np.ndarray]:
    """L^{-1} and U^{-1} for V = [T_k(x_j)] = L U, where L has identity diagonal blocks."""
    x = clenshaw_curtis_points(scale)
    n = len(x)
    upper = Chebyshev().evaluate(torch.from_numpy(x), n).numpy().T.copy()
    lower_inverse = np.eye(n)
    level = smolyak_level(np.arange(n))
    for current in range(scale):
        pivot, below = level == current, level > current
        factor = np.linalg.solve(upper[np.ix_(pivot, pivot)].T, upper[np.ix_(below, pivot)].T).T
        upper[below] -= factor @ upper[pivot]
        lower_inverse[below] -= factor @ lower_inverse[pivot]
    upper[level[:, None] > level] = 0
    upper_inverse = np.linalg.inv(upper)
    upper_inverse[level[:, None] > level] = 0
    return lower_inverse, upper_inverse


def _sweeps(index_set: SmolyakSet, matrix: np.ndarray) -> list[scipy.sparse.csr_matrix]:
    """For every coordinate the operator that applies ``matrix`` along this coordinate."""
    indices, n = index_set.indices, len(index_set)
    level = smolyak_level(np.arange(len(matrix)))
    total_level = level[indices].sum(axis=1)

    # Multi-indices are found by a random linear hash, which is easy to update if one coordinate
    # changes. All hashes are computed modulo 2^64.
    multipliers = (uniforms((index_set.dim,), 0, "hash") * 2.0 ** 64).astype(np.uint64) | np.uint64(1)
    hashes = (indices.astype(np.uint64) * multipliers).sum(axis=1, dtype=np.uint64)
    order = np.argsort(hashes)
    sorted_hashes = hashes[order]
    if np.any(sorted_hashes[1:] == sorted_hashes[:-1]):
        raise RuntimeError("hash collision")

    sweeps = []
    for axis in range(index_set.dim):
        rows, columns, entries = [], [], []
        for degree in np.unique(indices[:, axis]):
            members = np.flatnonzero(indices[:, axis] == degree)
            for other in np.flatnonzero(matrix[degree]):
                inside = total_level[members] - level[degree] + level[other] <= index_set.budget
                row = members[inside]
                change = int(other - degree) * int(multipliers[axis]) % 2 ** 64
                target = hashes[row] + np.uint64(change)
                rows.append(row)
                columns.append(order[np.searchsorted(sorted_hashes, target)])
                entries.append(np.full(len(row), matrix[degree, other]))
        sweeps.append(scipy.sparse.csr_matrix(
            (np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))), (n, n)))
    return sweeps
