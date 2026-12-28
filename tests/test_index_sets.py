from itertools import product

import numpy as np
import pytest

from apxkit.index_sets import (HyperbolicCross, ShiftedHyperbolicCross, SmolyakSet, TotalDegreeSet,
                               smolyak_level, smolyak_size)

CASES = [
    (SmolyakSet, lambda k: sum(smolyak_level(k)), 3),
    (TotalDegreeSet, sum, 5),
    (HyperbolicCross, lambda k: np.prod(np.maximum(1, k)), 6),
    (ShiftedHyperbolicCross, lambda k: np.prod(np.add(1, k)), 8),
]


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
@pytest.mark.parametrize("kind, cost, budget", CASES, ids=lambda case: getattr(case, "__name__", ""))
def test_contains_exactly_the_indices_within_the_budget(kind, cost, budget, dim):
    index_set = kind(dim, budget)
    found = list(map(tuple, index_set.indices.tolist()))
    expected = {k for k in product(range(9), repeat=dim) if cost(k) <= budget}
    assert len(found) == len(index_set) == len(expected)
    assert set(found) == expected


def test_two_sided_sets_contain_two_indices_per_frequency():
    index_set = TotalDegreeSet(2, 3, two_sided=True)
    frequencies = (index_set.indices + 1) // 2
    assert frequencies.sum(axis=1).max() == 3
    assert len(index_set) == 1 + 2 * 3 * 2 + 4 * 3  # origin, axes, interior


def test_levels():
    assert smolyak_level(np.arange(10)).tolist() == [0, 1, 1, 2, 2, 3, 3, 3, 3, 4]


@pytest.mark.parametrize("dim, scale", [(1, 0), (1, 5), (3, 4), (10, 3), (50, 2)])
def test_smolyak_size(dim, scale):
    assert smolyak_size(dim, scale) == len(SmolyakSet(dim, scale))


def test_known_sizes_of_sparse_grids():
    # The numbers of samples in the published results.
    assert [smolyak_size(2, s) for s in range(1, 5)] == [5, 13, 29, 65]
    assert smolyak_size(10, 6) == 171425
