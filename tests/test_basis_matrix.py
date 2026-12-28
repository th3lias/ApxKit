import numpy as np
import pytest
import torch

from apxkit import basis_matrix
from apxkit.bases import Chebyshev, Cosine, Faber, Fourier, Legendre
from apxkit.basis_matrix import BasisMatrix
from apxkit.index_sets import HyperbolicCross, ShiftedHyperbolicCross, SmolyakSet
from apxkit.seeding import uniforms

CASES = [(Legendre(), SmolyakSet(5, 3)), (Chebyshev(), HyperbolicCross(4, 7)),
         (Cosine(), ShiftedHyperbolicCross(7, 12)), (Fourier(), HyperbolicCross(3, 5, True)),
         (Faber(), SmolyakSet(1, 4)), (Legendre(), SmolyakSet(3, 0))]


def explicit(points, weights, basis, index_set):
    """The matrix by its definition."""
    table = basis.evaluate(torch.as_tensor(points), index_set.decomposition.n_degrees).numpy()
    columns = [weights * np.prod([table[k, :, j] for j, k in enumerate(index)], axis=0)
               for index in index_set.indices]
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("basis, index_set", CASES, ids=lambda case: type(case).__name__)
def test_agrees_with_the_definition(basis, index_set, stored, backend, monkeypatch):
    if not stored:
        monkeypatch.setattr(basis_matrix, "_MAX_STORED", 0)
        monkeypatch.setattr(basis_matrix, "_MAX_BATCH", 100)
        monkeypatch.setattr(basis_matrix, "_MAX_COLUMNS", 2)
    points = uniforms((321, index_set.dim), 0, "points")
    weights = 1 + uniforms((321,), 0, "weights")
    matrix = BasisMatrix(points, basis, index_set, backend, weights)
    expected = explicit(points, weights, basis, index_set)
    x, y = uniforms((len(index_set), 5), 0, "x") - 0.5, uniforms((321, 5), 0, "y") - 0.5

    tolerance = 1e-4 if backend.dtype == torch.float32 else 1e-12

    def close(actual, desired):
        np.testing.assert_allclose(actual.cpu().numpy(), desired, rtol=0,
                                   atol=tolerance * max(1, np.abs(desired).max()))

    close(matrix.dense(), expected)
    some = [0, len(index_set) - 1, len(index_set) // 2]
    close(matrix.columns(torch.tensor(some, device=backend.device)), expected[:, some])
    close(matrix.forward(backend.tensor(x)), expected @ x)
    close(matrix.adjoint(backend.tensor(y)), expected.T @ y)
    close(matrix.column_norms[:, 0], np.linalg.norm(expected, axis=0))
    close(matrix.gram(), expected.T @ expected)
    assert matrix.norm == pytest.approx(np.linalg.norm(expected, 2), rel=1e-2)


def test_rejects_points_of_wrong_dimension(backend):
    with pytest.raises(ValueError, match="shape"):
        BasisMatrix(np.zeros((3, 2)), Legendre(), SmolyakSet(3, 1), backend)
