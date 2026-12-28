"""ApxKit: approximation of functions of many variables from samples."""

from apxkit.backend import Backend
from apxkit.bases import Chebyshev, Cosine, Faber, Fourier, Legendre
from apxkit.methods import (Approximation, HyperbolicCrossDictionary, Regression, SampleTable,
                            ShiftedCrossDictionary, Smolyak, SmolyakDictionary, SparseGridMultiple)
from apxkit.points import ChebyshevPoints, UniformPoints
from apxkit.solvers import CoSaMP, LeastSquares, OrthogonalMatchingPursuit, SquareRootLasso

__all__ = [
    "Approximation", "Backend", "Chebyshev", "ChebyshevPoints", "CoSaMP", "Cosine", "Faber",
    "Fourier", "HyperbolicCrossDictionary", "LeastSquares", "Legendre",
    "OrthogonalMatchingPursuit", "Regression", "SampleTable", "ShiftedCrossDictionary", "Smolyak",
    "SmolyakDictionary", "SparseGridMultiple", "SquareRootLasso", "UniformPoints",
]
