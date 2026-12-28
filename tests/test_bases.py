import numpy as np
import pytest
import torch

from apxkit.bases import Chebyshev, Cosine, Faber, Fourier, Legendre

N = 4096
UNIFORM = torch.arange(N, dtype=torch.float64).add(0.5) / N
ARCSINE = (1 - torch.cos(np.pi * UNIFORM)) / 2
GAUSS_NODES, GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(20)


@pytest.mark.parametrize("basis, points", [(Chebyshev(), ARCSINE), (Cosine(), UNIFORM),
                                           (Fourier(), UNIFORM)], ids=str)
def test_orthonormal(basis, points):
    values = basis.evaluate(points, 12)
    torch.testing.assert_close(values @ values.T / N, torch.eye(12, dtype=torch.float64))


def test_legendre_is_orthonormal():
    values = Legendre().evaluate(torch.as_tensor((GAUSS_NODES + 1) / 2), 12)
    gram = (values * torch.as_tensor(GAUSS_WEIGHTS / 2)) @ values.T
    torch.testing.assert_close(gram, torch.eye(12, dtype=torch.float64))


def test_faber_functions_are_hats_on_dyadic_points():
    points = torch.linspace(0, 1, 9, dtype=torch.float64)
    values = Faber().evaluate(points, 9)
    assert torch.linalg.matrix_rank(values) == 9
    assert values.min() >= 0 and values.max() == 1


@pytest.mark.parametrize("basis", [Chebyshev(), Legendre(), Cosine(), Fourier()], ids=str)
def test_first_function_is_constant(basis):
    assert torch.all(basis.evaluate(UNIFORM, 3)[0] == 1)
