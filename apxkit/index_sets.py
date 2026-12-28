"""
Finite sets of multi-indices k = (k_1, ..., k_d) that select tensor-product basis functions.

All sets used here have the same structure: every one-dimensional index has a *cost*, the
costs of the coordinates are combined (added or multiplied), and a multi-index belongs to the
set if its total cost stays within a *budget*:

    Smolyak set          level(k_1) + ... + level(k_d)      <= scale
    total degree         k_1 + ... + k_d                    <= degree
    hyperbolic cross     max(1, k_1) * ... * max(1, k_d)    <= radius
    (1+k) cross          (1 + k_1) * ... * (1 + k_d)        <= radius

Such sets can be decomposed in a way that makes computations with the basis functions fast.
Divide the coordinates into two halves, these into quarters, and so on. Every multi-index with
several non-zero entries is split at the point of this binary tree at which its non-zero entries
are separated for the first time, k = (l, r). If l has cost c, then r can be any multi-index that
fits into the remaining budget. So if the possible parts are sorted by cost, the set consists of
*blocks* in which l and r run through intervals independently of each other.

The parts are called *factors*. There are few of them: 30 000 are enough for the 1.35 million
functions of the Smolyak set with d = 100 and scale 3.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

import numpy as np

_MAX_LEAF = 1000  # do not split coordinates further if there are at most this many indices


@dataclass(frozen=True)
class Block:
    """All products of a factor in ``left`` with one in ``right``, stored from ``start`` on."""

    start: int
    left: slice
    right: slice

    @property
    def n_left(self) -> int:
        return self.left.stop - self.left.start

    @property
    def n_right(self) -> int:
        return self.right.stop - self.right.start

    @property
    def stop(self) -> int:
        return self.start + self.n_left * self.n_right

    @property
    def left_major(self) -> bool:
        """Position of (l, r) is l * n_right + r if this is true, and r * n_left + l otherwise."""
        return self.n_left >= self.n_right


@dataclass(frozen=True)
class Decomposition:
    """
    Factors are numbered as follows. Factor 0 is the empty product. It is followed by the
    ``n_degrees - 1`` non-constant one-dimensional functions of the first coordinate, those of the
    second coordinate, etc. All others are products of two earlier factors: ``products`` contains
    the numbers of these two, in several tables that have to be processed one after the other.
    """

    n_degrees: int
    n_factors: int
    products: list[tuple[np.ndarray, np.ndarray]]
    blocks: list[Block]


@dataclass(frozen=True)
class _Table:
    """Consecutive factors that belong to the same coordinates, sorted by cost."""

    start: int
    costs: np.ndarray

    def count(self, budget) -> np.ndarray:
        """How many of the factors fit into the budget?"""
        return np.searchsorted(self.costs, budget, side="right")


@dataclass(frozen=True)
class IndexSet(ABC):
    """A set of multi-indices in ``dim`` coordinates with total cost at most ``budget``."""

    dim: int
    budget: int

    neutral_cost = 0  # cost of the index 0

    @abstractmethod
    def one_dimensional_costs(self) -> np.ndarray:
        """Costs of the one-dimensional indices 0, 1, 2, ... that fit into the budget."""

    @staticmethod
    def combine(a, b):
        """Total cost of two parts."""
        return a + b

    @staticmethod
    def remaining(budget, cost):
        """What is left of the budget for the second part, given the cost of the first."""
        return budget - cost

    def __len__(self) -> int:
        return self.decomposition.blocks[-1].stop

    @cached_property
    def decomposition(self) -> Decomposition:
        costs_1d = np.asarray(self.one_dimensional_costs(), dtype=np.int64)[1:]
        empty = _Table(0, np.array([self.neutral_cost]))
        products: list[tuple[np.ndarray, np.ndarray]] = []
        blocks = [Block(0, slice(0, 1), slice(0, 1))]
        n_factors = 1 + self.dim * len(costs_1d)
        leaf_size = self._leaf_size(costs_1d)

        def multiply(left: _Table, right: _Table, budget: int) -> _Table:
            """Table of all factors l, r and l * r within the budget."""
            nonlocal n_factors
            n_left, n_right = left.count(budget), right.count(budget)
            fits = right.count(self.remaining(budget, left.costs[:n_left]))
            i = np.repeat(np.arange(n_left), fits)
            j = np.arange(len(i)) - np.repeat(np.cumsum(fits) - fits, fits)
            first = np.concatenate([left.start + np.arange(n_left), right.start + np.arange(n_right),
                                    left.start + i])
            second = np.concatenate([np.zeros(n_left + n_right, dtype=np.int64), right.start + j])
            costs = np.concatenate([left.costs[:n_left], right.costs[:n_right],
                                    self.combine(left.costs[i], right.costs[j])])
            order = np.argsort(costs, kind="stable")
            products.append((first[order], second[order]))
            n_factors += len(order)
            return _Table(n_factors - len(order), costs[order])

        def add_blocks(left: _Table, right: _Table) -> None:
            """Add all products l * r to the set."""
            fits = right.count(self.remaining(self.budget, left.costs))
            bounds = np.flatnonzero(np.diff(fits, prepend=-1, append=-1))
            for i, j in zip(bounds[:-1], bounds[1:]):
                if fits[i]:
                    blocks.append(Block(blocks[-1].stop,
                                        slice(left.start + int(i), left.start + int(j)),
                                        slice(right.start, right.start + int(fits[i]))))

        def all_factors(first: int, last: int) -> _Table:
            """All indices with coordinates first, ..., last - 1, as factors."""
            if last - first == 1:
                return _Table(1 + first * len(costs_1d), costs_1d)
            middle = (first + last + 1) // 2
            return multiply(all_factors(first, middle), all_factors(middle, last), self.budget)

        def split(first: int, last: int) -> _Table | None:
            """
            Add all indices with coordinates first, ..., last - 1 to the set. Return those that
            can be combined with other coordinates.
            """
            if last - first <= leaf_size:
                table = all_factors(first, last)
                add_blocks(table, empty)
                return table
            middle = (first + last + 1) // 2
            left, right = split(first, middle), split(middle, last)
            add_blocks(left, right)
            if last - first == self.dim:
                return None
            return multiply(left, right, self.remaining(self.budget, costs_1d[0]))

        if len(costs_1d):
            split(0, self.dim)
        return Decomposition(1 + len(costs_1d), n_factors, products, blocks)

    def _leaf_size(self, costs_1d: np.ndarray) -> int:
        """Largest number of coordinates for which there are at most _MAX_LEAF indices."""
        costs = all_1d = np.concatenate([[self.neutral_cost], costs_1d])
        size = 1
        while size < self.dim:
            costs = self.combine(costs[:, None], all_1d).ravel()
            costs = costs[costs <= self.budget]
            if len(costs) > _MAX_LEAF:
                break
            size += 1
        return size

    @cached_property
    def factors(self) -> tuple[np.ndarray, np.ndarray]:
        """The numbers of the two factors of every function."""
        firsts, seconds = [], []
        for block in self.decomposition.blocks:
            left = np.arange(block.left.start, block.left.stop)
            right = np.arange(block.right.start, block.right.stop)
            if block.left_major:
                firsts.append(np.repeat(left, len(right)))
                seconds.append(np.tile(right, len(left)))
            else:
                firsts.append(np.tile(left, len(right)))
                seconds.append(np.repeat(right, len(left)))
        return np.concatenate(firsts), np.concatenate(seconds)

    @cached_property
    def indices(self) -> np.ndarray:
        """All multi-indices as an array of shape (len(self), dim)."""
        d = self.decomposition
        table = np.zeros((d.n_factors, self.dim), dtype=np.int32)
        n_1d, n_done = d.n_degrees - 1, 1
        for axis in range(self.dim):
            table[n_done:n_done + n_1d, axis] = np.arange(1, d.n_degrees)
            n_done += n_1d
        for first, second in d.products:
            table[n_done:n_done + len(first)] = table[first] + table[second]
            n_done += len(first)
        first, second = self.factors
        return table[first] + table[second]


def smolyak_level(degree: np.ndarray) -> np.ndarray:
    """Level at which a one-dimensional index appears: 0 | 1 2 | 3 4 | 5 ... 8 | 9 ... 16 | ..."""
    degree = np.asarray(degree)
    return np.where(degree <= 2, np.minimum(degree, 1),
                    np.ceil(np.log2(np.maximum(degree, 1)))).astype(np.int64)


@dataclass(frozen=True)
class SmolyakSet(IndexSet):
    """
    The indices of Smolyak's algorithm with Clenshaw-Curtis points; ``budget`` is the scale.

    Contains as many functions as the sparse grid of that scale has points.
    """

    def one_dimensional_costs(self) -> np.ndarray:
        return smolyak_level(np.arange(2 ** self.budget + 1 if self.budget else 1))


@dataclass(frozen=True)
class _FrequencySet(IndexSet):
    """Sets defined through frequencies; with ``two_sided`` indices 2j-1, 2j have frequency j."""

    two_sided: bool = False

    def _frequencies(self, largest: int) -> np.ndarray:
        if self.two_sided:
            return (np.arange(2 * largest + 1) + 1) // 2
        return np.arange(largest + 1)


@dataclass(frozen=True)
class TotalDegreeSet(_FrequencySet):
    """All k with k_1 + ... + k_d <= budget."""

    def one_dimensional_costs(self) -> np.ndarray:
        return self._frequencies(self.budget)


@dataclass(frozen=True)
class HyperbolicCross(_FrequencySet):
    """
    All k with max(1, k_1) * ... * max(1, k_d) <= budget.

    This is the set used in the SparseRecovery repository. It contains {0, 1}^d, hence at
    least 2^d functions: beyond d = 15 or so use :class:`ShiftedHyperbolicCross`.
    """

    neutral_cost = 1

    @staticmethod
    def combine(a, b):
        return a * b

    @staticmethod
    def remaining(budget, cost):
        return budget // cost

    def one_dimensional_costs(self) -> np.ndarray:
        return np.maximum(1, self._frequencies(self.budget))


@dataclass(frozen=True)
class ShiftedHyperbolicCross(HyperbolicCross):
    """All k with (1 + k_1) * ... * (1 + k_d) <= budget; stays small in high dimension."""

    def one_dimensional_costs(self) -> np.ndarray:
        return 1 + self._frequencies(self.budget - 1)


def smolyak_size(dim: int, scale: int) -> int:
    """Number of points of the Clenshaw-Curtis sparse grid, without constructing it."""
    new_per_level = [1, 2] + [2 ** (level - 1) for level in range(2, scale + 1)]
    counts = [1] + [0] * scale  # counts[c]: number of indices with total level c
    for _ in range(dim):
        counts = [sum(new_per_level[j] * counts[c - j] for j in range(c + 1))
                  for c in range(scale + 1)]
    return sum(counts)
