"""
The points and functions of arXiv:2506.24054, exactly as they were used for the published results.

The program of that time (branch ``main``) took the parameters c and w of the functions, the
Chebyshev points and the noise from the global random state of NumPy, which was started with the
seed 42 and used by whatever came next. So the numbers of one dimension depend on everything that
was computed before. This module repeats all calls that changed the random state, in the same order;
this takes a few seconds. NumPy guarantees that ``RandomState`` never changes.

"Published" means the journal version, i.e. the CSV files on the branch ``main``. Those in
``results/final_results`` of this branch belong to the first arXiv version, with other functions.

The published results come from three runs, each started with the same seed: d = 2, ..., 9, then
d = 10, and d = 11, ..., 100. Uniform points and test points have generators of their own.

Use these classes like the usual ones, with any method::

    Experiment(..., difficulty=PaperParameters(), test_points=PaperUniformPoints(),
               n_test_points=PaperTestSize(), precision="double")

Only the noise of the family NOISE is not repeated: its values are new, with the same distribution.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import numpy as np

from apxkit.functions import Difficulty
from apxkit.index_sets import smolyak_size
from apxkit.methods import SampleRule
from apxkit.points import ChebyshevPoints, UniformPoints

SEED = 42
N_FUNCTIONS = 50  # per family

# In the order in which the parameters were drawn.
FAMILIES = ("ZHOU", "CONTINUOUS", "CORNER_PEAK", "DISCONTINUOUS", "GAUSSIAN",
            "MOROKOFF_CALFISCH_1", "G_FUNCTION", "OSCILLATORY", "PRODUCT_PEAK", "NOISE")

LOW_DIM_SCALES = {d: tuple(range(1, largest + 1)) for d, largest in
                  {2: 9, 3: 9, 4: 9, 5: 8, 6: 7, 7: 7, 8: 6, 9: 6, 10: 6}.items()}
HIGH_DIM_SCALES = {d: (1, 2) for d in range(11, 101)}

_SCALES = LOW_DIM_SCALES | HIGH_DIM_SCALES
_FIRST_OF_A_RUN = (2, 10, 11)


@dataclass(frozen=True)
class PaperUniformPoints(UniformPoints):
    """The uniform points of the paper, and its test points."""

    def sample(self, n_points: int, dim: int, seed: int, purpose: str = "samples") -> np.ndarray:
        _check(dim, seed)
        # The same as np.random.default_rng(...).uniform(size=(n_points, dim)), but this method may
        # change in future versions of NumPy, in contrast to the raw numbers.
        raw = np.random.PCG64({"samples": SEED, "test": SEED + 42}[purpose]).random_raw(n_points * dim)
        return ((raw >> np.uint64(11)) * 2.0 ** -53).reshape(n_points, dim)


@dataclass(frozen=True)
class PaperChebyshevPoints(ChebyshevPoints):
    """
    The Chebyshev points of the paper.

    They are not those in ``results/final_results/used_grids/chebyshev_grid_*``, which do not lead
    to the published errors.
    """

    def sample(self, n_points: int, dim: int, seed: int, purpose: str = "samples") -> np.ndarray:
        _check(dim, seed)
        if purpose != "samples":
            raise ValueError("the test points of the paper are uniformly distributed")
        random = _random_state(dim)
        _draw_parameters(random, dim)
        parts, n_drawn = [], 0
        for part in _draw_chebyshev_points(random, dim):
            parts.append(part)
            n_drawn += len(part)
            if n_drawn >= n_points:
                return np.concatenate(parts)[:n_points]
        raise ValueError(f"the paper has only {n_drawn} Chebyshev points for d = {dim}")


@dataclass(frozen=True)
class PaperTestSize(SampleRule):
    """
    The number of test points in the paper.

    For d > 10 this is not what ``main.py`` on the branch ``main`` says. The number was found by
    comparison with the published errors, which are met up to rounding.
    """

    def count(self, dim: int, scale: int) -> int:
        return smolyak_size(dim, scale) if dim <= 10 else 100 * smolyak_size(dim, 2)


@dataclass(frozen=True)
class PaperParameters(Difficulty):
    """The parameters c and w of the functions in the paper."""

    def draw(self, name: str, dim: int, count: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
        _check(dim, seed)
        if count > N_FUNCTIONS or name not in FAMILIES:
            raise ValueError(f"the paper has {N_FUNCTIONS} functions of the families {FAMILIES}")
        parameters = _draw_parameters(_random_state(dim), dim)[FAMILIES.index(name)]
        return [(self.scale(u), w) for w, u in parameters[:count]]


def _check(dim: int, seed: int) -> None:
    if dim not in _SCALES or seed != SEED:
        raise ValueError(f"the paper has d = 2, ..., 100 and the seed {SEED}, not d = {dim}, {seed}")


# -- repetition of the old program -----------------------------------------------------------------

def _random_state(dim: int) -> np.random.RandomState:
    """The global random state at the moment when the old program came to this dimension."""
    random = np.random.RandomState()
    random.set_state(_state_before(dim))
    return random


@cache
def _state_before(dim: int) -> tuple:
    if dim in _FIRST_OF_A_RUN:
        return np.random.RandomState(SEED).get_state()
    random = _random_state(dim - 1)
    _draw_parameters(random, dim - 1)
    for _ in _draw_chebyshev_points(random, dim - 1):
        pass
    return random.get_state()


def _draw_parameters(random: np.random.RandomState, dim: int) -> np.ndarray:
    """For every family and function first w, then the numbers that become c."""
    return random.uniform(size=(len(FAMILIES), N_FUNCTIONS, 2, dim))


def _draw_chebyshev_points(random: np.random.RandomState, dim: int) -> Iterator[np.ndarray]:
    """The points that are added at every scale."""
    n_previous = 0
    for scale in _SCALES[dim]:
        n = smolyak_size(dim, scale)
        angles = random.uniform(-np.pi / 2, np.pi / 2, size=(dim, 2 * n - n_previous))
        n_previous = 2 * n
        yield (np.sin(angles.T) + 1) / 2
        # The noise at the points of Smolyak, LS uniform and LS Chebyshev. Only the number of calls
        # matters here.
        for n_samples in (n, 2 * n, 2 * n):
            for _ in range(N_FUNCTIONS):
                random.normal(size=n_samples)
