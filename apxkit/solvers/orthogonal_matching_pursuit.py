"""Orthogonal matching pursuit (OMP)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from apxkit.basis_matrix import BasisMatrix
from apxkit.solvers.base import Progress, Solution, Solver

# These bounds for the memory determine how many functions are treated at once.
_GRAM_ENTRIES = 2 ** 27  # numbers in all inverse Cholesky factors
_COLUMN_ENTRIES = 2 ** 29  # numbers in all selected columns
_CHUNK = 512  # allocate memory for that many columns at once


@dataclass(frozen=True)
class OrthogonalMatchingPursuit(Solver):
    """
    Greedy sparse approximation.

    In every step the basis function that correlates most with the residual is selected, and the
    coefficients of all selected functions are recomputed by least squares.

    Follows ``algorithms/OMP.py`` of https://github.com/Zeppo1994/SparseRecovery, but treats many
    functions at once: every function has its own selection, while the expensive product with the
    whole dictionary is shared.

    :param tolerance: stop when the residual is this small relative to the function values
    :param atoms_per_sample: select at most this fraction of the number of samples; too many
        functions fit the samples but not the function in between (overfitting)
    :param max_atoms: absolute limit for the number of selected functions
    """

    tolerance: float = 1e-6
    atoms_per_sample: float = 0.1
    max_atoms: int = 1000

    def _solve_normalised(self, matrix: BasisMatrix, b: Tensor) -> Solution:
        limit = min(self.max_atoms, max(1, int(self.atoms_per_sample * matrix.shape[0])),
                    *matrix.shape)
        group = max(1, min(_GRAM_ENTRIES // limit ** 2,
                           _COLUMN_ENTRIES // (limit * matrix.shape[0])))
        parts = [self._pursue(matrix, part, limit) for part in b.split(group, dim=1)]
        return Solution(torch.cat([part.coefficients for part in parts], dim=1),
                        max(part.iterations for part in parts))

    def _pursue(self, matrix: BasisMatrix, b: Tensor, limit: int) -> Solution:
        n, q = matrix.shape[1], b.shape[1]
        device, functions = b.device, torch.arange(b.shape[1], device=b.device)
        atoms = _SelectedColumns(matrix)
        selected = torch.zeros(limit, q, dtype=torch.int64, device=device)
        available = torch.ones(n, q, dtype=torch.bool, device=device)
        active = torch.ones(q, dtype=torch.bool, device=device)

        # For every function: W = L^{-1}, where L is the Cholesky factor of the Gram matrix of the
        # selected columns A_S. The coefficients are x = W^T W A_S^T b. A new column adds one row
        # to W and changes nothing else, so x can be updated.
        inverse = torch.zeros(q, limit, limit, dtype=torch.float64, device=device)
        x = torch.zeros(limit, q, dtype=torch.float64, device=device)
        n_selected = 0
        residual = b.to(matrix.dtype)
        progress = Progress("OMP")

        for k in range(limit):
            active &= torch.linalg.vector_norm(residual, dim=0) > self.tolerance
            if not active.any():
                break
            progress.update(k, int(active.sum()))
            correlation = (matrix.adjoint(residual) / matrix.column_norms).abs_()
            new = torch.where(available, correlation, -1).argmax(dim=0)
            available[new, functions] = False
            selected[k] = new
            column = atoms.add(new)

            products = atoms.inner_products(column, selected[:k]).T.double().unsqueeze(2)
            row = inverse[:, :k, :k] @ products  # the new row of L without the diagonal entry
            norm2 = matrix.column_norms[new, 0].double() ** 2
            pivot2 = norm2 - row.square().sum(dim=(1, 2))

            # Functions that are finished, or whose new column is numerically dependent on the
            # previous ones, are not changed any more: their rows of W are zero.
            active &= pivot2 > 1e-6 * norm2
            inverse_pivot = torch.where(active, pivot2, torch.inf).rsqrt()
            new_row = -(row.mT @ inverse[:, :k, :k]).squeeze(1) * inverse_pivot[:, None]
            inverse[:, k, :k] = new_row
            inverse[:, k, k] = inverse_pivot

            # The new column, made orthogonal to the previous ones, is orthogonal to the part of
            # b that has been approximated already. So its product with b is that with the residual.
            z = (column.double() * residual).sum(dim=0) * inverse_pivot
            x[:k] += new_row.T * z
            x[k] = inverse_pivot * z
            n_selected = k + 1
            residual = (b - atoms.combine(x[:n_selected], selected[:n_selected])).to(matrix.dtype)

        coefficients = torch.zeros(n, q, dtype=matrix.dtype, device=device)
        coefficients.scatter_add_(0, selected[:n_selected], x[:n_selected].to(matrix.dtype))
        return Solution(coefficients, n_selected)


class _SelectedColumns:
    """
    The columns of A that have been selected for at least one function.

    Different functions select many common columns, so this needs far less memory than storing
    the columns for every function separately.
    """

    def __init__(self, matrix: BasisMatrix):
        self._matrix = matrix
        self._position = torch.full((matrix.shape[1],), -1, dtype=torch.int64,
                                    device=matrix.backend.device)
        self._chunks: list[Tensor] = []  # each contains _CHUNK columns, stored as rows
        self._size = 0

    def add(self, columns: Tensor) -> Tensor:
        """Remember the given columns and return them as a dense matrix."""
        values = self._matrix.columns(columns)
        for i, column in enumerate(columns.tolist()):
            if self._position[column] < 0:
                chunk, row = divmod(self._size, _CHUNK)
                if row == 0:
                    self._chunks.append(values.new_zeros(_CHUNK, len(values)))
                self._chunks[chunk][row] = values[:, i]
                self._position[column] = self._size
                self._size += 1
        return values

    def inner_products(self, vectors: Tensor, selected: Tensor) -> Tensor:
        """A[:, selected[i, j]] . vectors[:, j] for all i, j."""
        products = torch.cat([chunk @ vectors for chunk in self._chunks])
        return products.gather(0, self._position[selected])

    def combine(self, x: Tensor, selected: Tensor) -> Tensor:
        """sum_i x[i, j] * A[:, selected[i, j]] for all j."""
        coefficients = x.new_zeros(len(self._chunks) * _CHUNK, x.shape[1])
        coefficients.scatter_add_(0, self._position[selected], x)
        parts = coefficients.to(self._matrix.dtype).split(_CHUNK)
        return sum(chunk.T @ part for chunk, part in zip(self._chunks, parts))
