"""
One-dimensional function systems phi_0, phi_1, phi_2, ... on [0, 1].

Multivariate basis functions are products phi_{k_1}(x_1) * ... * phi_{k_d}(x_d). Every system
is orthonormal with respect to the density stated in its docstring (except the hat functions).
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Basis(ABC):
    """A one-dimensional function system."""

    two_sided = False  # True if phi_{2j-1} and phi_{2j} share the frequency j

    @abstractmethod
    def evaluate(self, x: Tensor, count: int) -> Tensor:
        """Values of the first ``count`` functions; shape (count, *x.shape)."""


@dataclass(frozen=True)
class Chebyshev(Basis):
    """Chebyshev polynomials, orthonormal for the Chebyshev (arcsine) density."""

    def evaluate(self, x: Tensor, count: int) -> Tensor:
        angle = torch.arccos((2 * x - 1).clamp(-1, 1))
        return _normalised_cosines(angle, count)


@dataclass(frozen=True)
class Legendre(Basis):
    """
    Legendre polynomials, orthonormal for the uniform density.

    On a downward closed index set they span the same polynomials as :class:`Chebyshev`. The
    least-squares approximation is therefore identical, but the linear systems are far better
    conditioned, because least squares measures the error in the uniform density.
    """

    def evaluate(self, x: Tensor, count: int) -> Tensor:
        t = 2 * x - 1
        values = torch.ones(count, *x.shape, dtype=x.dtype, device=x.device)
        if count > 1:
            values[1] = t
        for k in range(1, count - 1):
            values[k + 1] = ((2 * k + 1) * t * values[k] - k * values[k - 1]) / (k + 1)
        for k in range(1, count):
            values[k] *= math.sqrt(2 * k + 1)
        return values


@dataclass(frozen=True)
class Cosine(Basis):
    """Half-period cosines cos(pi k x), orthonormal for the uniform density."""

    def evaluate(self, x: Tensor, count: int) -> Tensor:
        return _normalised_cosines(math.pi * x, count)


@dataclass(frozen=True)
class Fourier(Basis):
    """
    Real trigonometric system 1, cos(2 pi x), sin(2 pi x), cos(4 pi x), ... for periodic
    functions, orthonormal for the uniform density.
    """

    two_sided = True

    def evaluate(self, x: Tensor, count: int) -> Tensor:
        values = torch.empty(count, *x.shape, dtype=x.dtype, device=x.device)
        values[0] = 1
        for k in range(1, count):
            angle = 2 * math.pi * ((k + 1) // 2) * x
            values[k] = math.sqrt(2) * (torch.cos(angle) if k % 2 else torch.sin(angle))
        return values


@dataclass(frozen=True)
class Faber(Basis):
    """
    Hierarchical hat functions on equidistant knots; piecewise linear, not orthonormal.

    phi_0 is centred at 1/2 with slope 1, phi_1 and phi_2 sit at the end points, and every
    further level adds the new knots of a grid with half the spacing.
    """

    def evaluate(self, x: Tensor, count: int) -> Tensor:
        centres, widths = [0.5, 0.0, 1.0], [1.0, 0.5, 0.5]
        level = 2
        while len(centres) < count:
            width = 2.0 ** -level
            centres += [j * width for j in range(1, 2 ** level, 2)]
            widths += [width] * 2 ** (level - 1)
            level += 1
        shape = (count, *[1] * x.dim())
        centre = torch.tensor(centres[:count], dtype=x.dtype, device=x.device).view(shape)
        width = torch.tensor(widths[:count], dtype=x.dtype, device=x.device).view(shape)
        return (1 - (x - centre).abs() / width).clamp_min(0)


def _normalised_cosines(angle: Tensor, count: int) -> Tensor:
    """The functions 1, sqrt(2) cos(angle), sqrt(2) cos(2 angle), ..."""
    k = torch.arange(count, dtype=angle.dtype, device=angle.device)
    values = math.sqrt(2) * torch.cos(k.view(-1, *[1] * angle.dim()) * angle)
    values[0] = 1
    return values
