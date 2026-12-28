import numpy as np
import pytest

from apxkit.functions import FAMILIES, Difficulty, draw_functions
from apxkit.points import ChebyshevPoints, UniformPoints
from apxkit.seeding import uniforms

FIXED_DIM = {"SR_BSPLINES": 7}


@pytest.mark.parametrize("name", FAMILIES)
def test_values_are_finite_and_reproducible(name):
    dim = FIXED_DIM.get(name, 6)
    x = uniforms((500, dim), 0, "x")
    first, second = (draw_functions(name, dim, 3, seed=1) for _ in range(2))
    for f, g in zip(first, second):
        assert f(x).shape == (500,)
        assert np.all(np.isfinite(f(x)))
        np.testing.assert_array_equal(f.sample(x), g.sample(x))


def test_parameters_do_not_depend_on_the_number_of_functions():
    few, many = (draw_functions("GAUSSIAN", 4, count, seed=1) for count in (2, 9))
    for f, g in zip(few, many):
        np.testing.assert_array_equal(f.c, g.c)
        np.testing.assert_array_equal(f.w, g.w)
    assert not np.array_equal(many[0].c, many[1].c)
    assert not np.array_equal(few[0].c, draw_functions("CONTINUOUS", 4, 1, seed=1)[0].c)


def test_difficulty():
    u = np.array([0.2, 0.5, 0.3])
    assert Difficulty().scale(u).sum() == pytest.approx(3)
    assert Difficulty(mean=2).scale(u).sum() == pytest.approx(6)
    np.testing.assert_allclose(Difficulty(total=1).scale(u), u)
    c = Difficulty(total=1, decay=1).scale(np.ones(3))
    np.testing.assert_allclose(c, np.array([1, 1 / 2, 1 / 3]) / (11 / 6))


def test_formulas_by_hand():
    x, c, w = np.array([[0.5, 0.25]]), np.array([1.5, 0.5]), np.array([0.6, 0.2])

    def value(name):
        return FAMILIES[name].formula(x, c, w)[0]

    assert value("OSCILLATORY") == pytest.approx(np.cos(3 * 0.875 + 2 * np.pi * 0.6))
    assert value("PRODUCT_PEAK") == pytest.approx(1 / (1 / 2.25 + 0.01) / (4 + 0.0025))
    assert value("CORNER_PEAK") == pytest.approx(1.875 ** -3)
    assert value("GAUSSIAN") == pytest.approx(np.exp(-25 * (0.15 ** 2 + 0.025 ** 2)))
    assert value("CONTINUOUS") == pytest.approx(np.exp(-(0.15 + 0.025) / 2))
    assert value("DISCONTINUOUS") == 0  # 0.25 > 0.2
    assert value("G_FUNCTION") == pytest.approx((0.6 + 1.5) / 2.5 * (1.2 + 0.5) / 1.5)
    assert value("MOROKOFF_CALFISCH_1") == pytest.approx(2.25 * np.sqrt(1.35 * 0.325))
    assert value("MOROKOFF_CALFISCH_2") == pytest.approx((2 - 0.75 + 0.6) * (2 - 0.125 + 0.2) / 2.25)
    assert value("ROOS_ARNOLD") == pytest.approx(0.4 * 1.7)
    assert value("BRATLEY") == pytest.approx(-0.15 + 0.15 * -0.075)
    assert value("NOISE") == 0


def test_noise_is_added_to_the_samples_only():
    f, g = draw_functions("NOISE", 3, 2, seed=1)
    x = uniforms((10000, 3), 0, "x")
    assert np.all(f(x) == 0)
    assert f.sample(x).std() == pytest.approx(1e-7, rel=0.05)
    assert not np.array_equal(f.sample(x), g.sample(x))


@pytest.mark.parametrize("name, dim, points", [
    ("SR_BUMP", 5, UniformPoints()), ("SR_BSPLINES", 7, UniformPoints()),
    ("SR_QUADRATIC", 6, ChebyshevPoints()), ("SR_KINK", 6, ChebyshevPoints())])
def test_functions_of_sparse_recovery_have_norm_one(name, dim, points):
    x = points.sample(400_000, dim, seed=0)
    assert np.sqrt(np.mean(draw_functions(name, dim, 1, 0)[0](x) ** 2)) == pytest.approx(1, abs=0.02)


def test_family_with_fixed_dimension():
    with pytest.raises(ValueError, match="dimension 7"):
        draw_functions("SR_BSPLINES", 6, 1, seed=0)
