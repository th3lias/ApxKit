import numpy as np
import pytest

from apxkit.backend import Backend
from apxkit.functions import draw_functions
from apxkit.methods import Smolyak
from apxkit.seeding import uniforms
from apxkit.smolyak import SmolyakInterpolation, clenshaw_curtis_points


@pytest.mark.parametrize("dim, scale", [(1, 0), (1, 5), (2, 7), (4, 4), (9, 3), (30, 2)])
def test_interpolates(dim, scale, device):
    prepared = Smolyak().prepare(dim, scale, seed=0, backend=Backend.create(device))
    values = uniforms((len(prepared.points), 3), 0, "values")
    np.testing.assert_allclose(prepared.fit(values)(prepared.points), values, atol=1e-11)


def test_points_are_distinct_and_nested():
    small, large = (set(map(tuple, SmolyakInterpolation(3, s).points)) for s in (3, 4))
    assert len(small) == 69 and len(large) == 177
    assert small < large


def test_one_dimensional_points():
    np.testing.assert_allclose(np.sort(clenshaw_curtis_points(2)),
                               (1 - np.cos(np.pi * np.arange(5) / 4)) / 2, atol=1e-15)


def test_exact_for_polynomials(device):
    # Smolyak's algorithm of scale s reproduces polynomials of total degree s.
    def polynomial(x):
        return (x[:, 0] * x[:, 1] * x[:, 2] - x[:, 3] ** 3 + 2)[:, None]

    prepared = Smolyak().prepare(4, 3, seed=0, backend=Backend.create(device))
    x = uniforms((100, 4), 0, "x")
    approximation = prepared.fit(polynomial(prepared.points))
    np.testing.assert_allclose(approximation(x), polynomial(x), atol=1e-13)


def test_agrees_with_tasmanian():
    tasmanian = pytest.importorskip("TasmanianSG")
    grid = tasmanian.makeGlobalGrid(5, 1, 4, "level", "clenshaw-curtis")
    points = (grid.getNeededPoints() + 1) / 2
    f = draw_functions("CONTINUOUS", 5, 1, seed=0)[0]
    grid.loadNeededPoints(f(points)[:, None])
    x = uniforms((200, 5), 0, "x")
    prepared = Smolyak().prepare(5, 4, seed=0, backend=Backend.create("cpu"))
    np.testing.assert_allclose(prepared.fit(f(prepared.points)[:, None])(x),
                               grid.evaluateBatch(2 * x - 1), atol=1e-11)
