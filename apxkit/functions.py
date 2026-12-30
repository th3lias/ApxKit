"""
Families of test functions on the unit cube [0, 1]^d.

Most families have two parameter vectors: c >= 0 controls how difficult the function is in each
coordinate, and w in [0, 1]^d shifts it. The parameters are drawn at random but reproducibly.

References:
    A. Genz, https://www.sfu.ca/~ssurjano/integration.html
    M. Moeller, S. Neumayer, K. Pozharska, T. Sommerfeld, T. Ullrich, arXiv:2503.16209
        (the families whose names start with SR)
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from apxkit.seeding import uniforms

Formula = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Family:
    """
    :param formula: maps points of shape (m, d) and parameters c, w to m function values
    :param label: name used in plots and tables
    :param noise: standard deviation of the noise that is added to the samples
    :param has_parameters: whether the formula depends on c and w
    :param only_dim: the dimension for which the function is defined, if there is only one
    """

    name: str
    label: str
    formula: Formula
    noise: float = 0.0
    has_parameters: bool = True
    only_dim: int | None = None


FAMILIES: dict[str, Family] = {}


def _family(name: str, label: str, **options) -> Callable[[Formula], Formula]:
    """Decorator that registers a formula as a family of test functions."""
    def register(formula: Formula) -> Formula:
        FAMILIES[name] = Family(name, label, formula, **options)
        return formula
    return register


@dataclass(frozen=True)
class Difficulty:
    """
    Distribution of the parameter c.

    The entries of c are uniform random numbers times j^(-decay) for coordinate j, scaled such
    that c_1 + ... + c_d = total, or = d * mean if no total is given.

    With the default (which was used in arXiv:2506.24054) all coordinates are equally important
    and the functions get harder in high dimension. With a fixed total the difficulty does not
    grow with d, and with decay > 0 most coordinates have little influence.
    """

    mean: float = 1.0
    total: float | None = None
    decay: float = 0.0

    def scale(self, u: np.ndarray) -> np.ndarray:
        dim = len(u)
        c = u * np.arange(1, dim + 1) ** -float(self.decay)
        return c / c.sum() * (dim * self.mean if self.total is None else self.total)

    def draw(self, name: str, dim: int, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """The parameters c and w of the first ``count`` members of a family."""
        parameters = uniforms((count, 2, dim), seed, "function", name, dim)
        return [(self.scale(u), w) for u, w in parameters]


@dataclass(frozen=True, eq=False)
class TestFunction:
    """One member of a family."""

    __test__ = False  # not a test, even though pytest would think so

    family: Family
    c: np.ndarray
    w: np.ndarray
    noise_name: tuple  # identifies the noise, see apxkit.seeding

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Exact function values."""
        return self.family.formula(points, self.c, self.w)

    def sample(self, points: np.ndarray) -> np.ndarray:
        """Function values as seen by the approximation methods, i.e. with noise."""
        values = self(points)
        if self.family.noise:
            values = values + self.family.noise * ndtri(uniforms((len(points),), *self.noise_name))
        return values


def draw_functions(name: str, dim: int, count: int, seed: int,
                   difficulty: Difficulty = Difficulty()) -> list[TestFunction]:
    """
    The first ``count`` random members of a family.

    They depend on the family, the dimension and the seed only. A family without parameters has
    a single member.
    """
    family = FAMILIES[name]
    if family.only_dim not in (None, dim):
        raise ValueError(f"{name} is only defined in dimension {family.only_dim}, not {dim}")
    if not family.has_parameters and not family.noise:
        count = 1
    return [TestFunction(family, c, w, (seed, "noise", name, dim, i))
            for i, (c, w) in enumerate(difficulty.draw(name, dim, count, seed))]


# -- functions used in arXiv:2506.24054 (and the rational peak) -----------------------------------

@_family("OSCILLATORY", "Oscillatory")
def _oscillatory(x, c, w):
    return np.cos(3 * x @ c + 2 * np.pi * w[0])


@_family("PRODUCT_PEAK", "Product Peak")
def _product_peak(x, c, w):
    return np.prod(1 / (1 / c ** 2 + (x - w) ** 2), axis=1)


@_family("RATIONAL_PEAK", "Rational Peak")
def _rational_peak(x, c, w):
    """The product peak divided by (c_1 * ... * c_d)^2, which would underflow for large d."""
    return np.prod(1 / (1 + (c * (x - w)) ** 2), axis=1)


@_family("CORNER_PEAK", "Corner Peak")
def _corner_peak(x, c, w):
    return (1 + x @ c) ** -(x.shape[1] + 1.0)


@_family("GAUSSIAN", "Gaussian")
def _gaussian(x, c, w):
    return np.exp(-50 / x.shape[1] * np.sum((c * (x - w)) ** 2, axis=1))


@_family("CONTINUOUS", "Continuous")
def _continuous(x, c, w):
    return np.exp(-np.abs(x - w) @ c / x.shape[1])


@_family("DISCONTINUOUS", "Discontinuous")
def _discontinuous(x, c, w):
    inside = np.all(x[:, :2] <= w[:2], axis=1)
    return np.where(inside, np.exp(x @ c), 0.0)


@_family("G_FUNCTION", "Ridge Product")
def _g_function(x, c, w):
    return np.prod((np.abs(4 * x - 2 - w) + c) / (1 + c), axis=1)


@_family("MOROKOFF_CALFISCH_1", "Geometric Mean")
def _morokoff_caflisch_1(x, c, w):
    d = x.shape[1]
    return (1 + 1 / d) ** d * np.prod(x * c + w, axis=1) ** (1 / d)


@_family("MOROKOFF_CALFISCH_2", "Morokoff-Caflisch 2")
def _morokoff_caflisch_2(x, c, w):
    d = x.shape[1]
    return np.prod((d - c * x + w) / (d - 0.5), axis=1)


@_family("ROOS_ARNOLD", "Roos-Arnold")
def _roos_arnold(x, c, w):
    return np.prod(np.abs(4 * c * x - 2 - w), axis=1)


@_family("BRATLEY", "Bratley")
def _bratley(x, c, w):
    signs = (-1.0) ** np.arange(1, x.shape[1] + 1)
    return np.cumprod(c * x - w, axis=1) @ signs


@_family("ZHOU", "Bimodal Gaussian")
def _zhou(x, c, w):
    return _gaussian(x, c, w) + _gaussian(x, c, 1 - w)


@_family("NOISE", "Noise", noise=1e-7, has_parameters=False)
def _zero(x, c, w):
    return np.zeros(len(x))


# -- functions used in arXiv:2503.16209, normalised in L_2 ----------------------------------------

@_family("SR_BUMP", "Periodic Bump", has_parameters=False)
def _sr_bump(x, c, w):
    """Compactly supported bump; normalised for the uniform density ("Fun1", there d = 5)."""
    factor = 15 / (4 * math.sqrt(3)) * 5 ** 0.75
    return np.prod(factor * np.maximum(0.2 - (x - 0.5) ** 2, 0), axis=1)


@_family("SR_BSPLINES", "Sum of B-Splines", has_parameters=False, only_dim=7)
def _sr_bsplines(x, c, w):
    """Periodic splines in 3 and 4 variables; normalised for the uniform density ("Fun2")."""
    t = np.minimum(x, 1 - x)
    linear = math.sqrt(3 / 4) * 4 * t
    cubic = math.sqrt(315 / 604) * np.where(t < 0.25, 128 / 3 * t ** 3,
                                            8 / 3 - 32 * t + 128 * t ** 2 - 128 * t ** 3)
    norm2 = 2 + 2 * math.sqrt(3 / 4) ** 3 * math.sqrt(315 / 604) ** 4
    return (np.prod(linear[:, [0, 2, 3]], axis=1)
            + np.prod(cubic[:, [1, 4, 5, 6]], axis=1)) / math.sqrt(norm2)


@_family("SR_QUADRATIC", "Piecewise Quadratic", has_parameters=False)
def _sr_quadratic(x, c, w):
    """Kink in the second derivative; normalised for the Chebyshev density ("Fun3", d = 6)."""
    t = 2 * x - 1
    factor = math.sqrt(1024 / (367 - 256 / math.pi))
    return np.prod(factor * (0.5 - t / 2 + np.where(t <= 0, -t ** 2 / 4, t ** 2 / 8)), axis=1)


@_family("SR_KINK", "Kink", has_parameters=False)
def _sr_kink(x, c, w):
    """Product of absolute values; normalised for the Chebyshev density ("Fun4", d = 6)."""
    t = 2 * x - 1
    norm2 = (4.8 + 6.4 * math.asin(0.8)) / math.pi + 18.49
    return np.prod((np.abs(8 * t - 6.4) + 1) / (2 * math.sqrt(norm2)), axis=1)
