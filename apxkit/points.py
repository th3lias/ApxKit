"""Where a function is sampled: random point sets in the unit cube [0, 1]^d."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from apxkit.seeding import uniforms


@dataclass(frozen=True)
class RandomPoints(ABC):
    """
    Independent random points.

    The points depend on the seed, the dimension and the distribution. They are nested: the
    first n of N points are the same points that one gets when asking for n points.
    """

    def sample(self, n_points: int, dim: int, seed: int, purpose: str = "samples") -> np.ndarray:
        """Point sets for different purposes are independent of each other."""
        return self._transform(uniforms((n_points, dim), seed, purpose, type(self).__name__, dim))

    @abstractmethod
    def _transform(self, u: np.ndarray) -> np.ndarray:
        """Map uniform random numbers to the distribution of the points."""

    @abstractmethod
    def weights(self, points: np.ndarray) -> np.ndarray:
        """
        1 / sqrt(density) at the given points.

        With these weights the least-squares error approximates the L_2 error with respect to
        the uniform distribution, no matter how the points are distributed.
        """


@dataclass(frozen=True)
class UniformPoints(RandomPoints):
    """Uniformly distributed points."""

    def _transform(self, u: np.ndarray) -> np.ndarray:
        return u

    def weights(self, points: np.ndarray) -> np.ndarray:
        return np.ones(len(points))


@dataclass(frozen=True)
class ChebyshevPoints(RandomPoints):
    """Points with the Chebyshev (arcsine) density, which cluster at the boundary."""

    def _transform(self, u: np.ndarray) -> np.ndarray:
        return (np.sin(np.pi * (u - 0.5)) + 1) / 2

    def weights(self, points: np.ndarray) -> np.ndarray:
        return np.sqrt(np.prod(np.pi * np.sqrt(points * (1 - points)), axis=1))
