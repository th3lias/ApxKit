"""
The experiments that can be started from the command line.

To define a new one, add it to the list at the end. Every result is stored under its complete
configuration, so experiments may overlap or be extended without computing anything twice.
"""

from apxkit.bases import Chebyshev, Cosine, Fourier, Legendre
from apxkit.experiment import Experiment
from apxkit.functions import Difficulty
from apxkit.methods import (HyperbolicCrossDictionary, Regression, SampleTable,
                            ShiftedCrossDictionary, Smolyak, SmolyakDictionary, SparseGridMultiple)
from apxkit.points import ChebyshevPoints, UniformPoints
from apxkit.solvers import CoSaMP, LeastSquares, OrthogonalMatchingPursuit, SquareRootLasso

UNIFORM, CHEBYSHEV = UniformPoints(), ChebyshevPoints()

# The ten families of arXiv:2506.24054.
PAPER_FAMILIES = ("ZHOU", "CONTINUOUS", "CORNER_PEAK", "DISCONTINUOUS", "GAUSSIAN",
                  "MOROKOFF_CALFISCH_1", "G_FUNCTION", "OSCILLATORY", "PRODUCT_PEAK", "NOISE")

# Families for high dimension: smooth, with kinks, oscillating, and three that are hard.
HIGH_DIM_FAMILIES = ("GAUSSIAN", "RATIONAL_PEAK", "OSCILLATORY", "CONTINUOUS", "BRATLEY",
                     "CORNER_PEAK", "G_FUNCTION", "NOISE")

SMOLYAK = Smolyak()
LS_UNIFORM = Regression(LeastSquares(), UNIFORM, Legendre())
LS_CHEBYSHEV = Regression(LeastSquares(), CHEBYSHEV, Legendre(), weighted=True)


def sparse(solver, dictionary=SmolyakDictionary(extra_scale=1)) -> Regression:
    """Sparse recovery from the same samples as LS_UNIFORM, but with a larger dictionary."""
    return Regression(solver, UNIFORM, Legendre(), dictionary=dictionary)


SPARSE_METHODS = {
    "OMP": sparse(OrthogonalMatchingPursuit()),
    "CoSaMP": sparse(CoSaMP(sparsity_per_sample=0.1)),
    "rLASSO": sparse(SquareRootLasso()),
}

SMOKE = Experiment(
    name="smoke",
    purpose="Quick check that everything works; a minute or two on any computer.",
    methods={"Smolyak": SMOLYAK, "LS uniform": LS_UNIFORM, "LS Chebyshev": LS_CHEBYSHEV,
             **SPARSE_METHODS},
    scales={2: (1, 2, 3, 4), 5: (1, 2), 10: (1, 2)},
    families=("GAUSSIAN", "CONTINUOUS", "RATIONAL_PEAK", "NOISE"),
    n_functions=5,
    n_test_points=5_000,
)

LOW_DIM = Experiment(
    name="low-dim",
    purpose="Sparse grids vs. random points in low dimension, as in arXiv:2506.24054.",
    methods={"Smolyak": SMOLYAK, "LS uniform": LS_UNIFORM, "LS Chebyshev": LS_CHEBYSHEV},
    scales={2: tuple(range(1, 10)), 3: tuple(range(1, 10)), 4: tuple(range(1, 10)),
            5: tuple(range(1, 9)), 6: tuple(range(1, 8)), 7: tuple(range(1, 8)),
            8: tuple(range(1, 7)), 9: tuple(range(1, 7)), 10: tuple(range(1, 7))},
    families=PAPER_FAMILIES,
)

LOW_DIM_SPARSE = Experiment(
    name="low-dim-sparse",
    purpose="Does sparse recovery beat least squares with the same samples in low dimension?",
    methods={"Smolyak": SMOLYAK, "LS uniform": LS_UNIFORM, **SPARSE_METHODS},
    scales={3: (2, 3, 4, 5, 6), 5: (1, 2, 3, 4, 5), 10: (1, 2, 3, 4)},
    families=PAPER_FAMILIES,
)


def high_dim(name: str, purpose: str, difficulty: Difficulty) -> Experiment:
    return Experiment(
        name=name,
        purpose=purpose,
        methods={"Smolyak": SMOLYAK, "LS uniform": LS_UNIFORM, **SPARSE_METHODS,
                 "rLASSO cross": sparse(SquareRootLasso(), ShiftedCrossDictionary(factor=10.0))},
        scales={10: (1, 2, 3), 20: (1, 2, 3), 30: (1, 2), 50: (1, 2), 75: (1, 2), 100: (1, 2)},
        families=HIGH_DIM_FAMILIES,
        n_functions=20,
        n_test_points=20_000,
        difficulty=difficulty,
    )


HIGH_DIM_HARD = high_dim(
    "high-dim-hard",
    "High dimension, functions as in arXiv:2506.24054: they get harder with d.",
    Difficulty(mean=1.0))

HIGH_DIM_EQUAL = high_dim(
    "high-dim-equal",
    "High dimension, all variables equally important, but c_1 + ... + c_d = 5 for every d.",
    Difficulty(total=5.0))

HIGH_DIM_DECAY = high_dim(
    "high-dim-decay",
    "High dimension, c_1 + ... + c_d = 5 and variable j has an importance of about 1/j.",
    Difficulty(total=5.0, decay=1.0))

# The largest matrix has 3.7e12 entries; it would need 15 TB in single precision.
HIGH_DIM_LARGE = Experiment(
    name="high-dim-large",
    purpose="Continues high-dim-decay with up to 2.7 million samples and 1.35 million functions.",
    methods={"Smolyak": SMOLYAK, "LS uniform": LS_UNIFORM, "CoSaMP": SPARSE_METHODS["CoSaMP"],
             "rLASSO": SPARSE_METHODS["rLASSO"]},
    scales={20: (4,), 30: (3, 4), 50: (3,), 75: (3,), 100: (3,)},
    max_samples={"CoSaMP": 100_000, "rLASSO": 100_000},
    families=("GAUSSIAN", "RATIONAL_PEAK", "OSCILLATORY", "CONTINUOUS"),
    n_functions=20,
    n_test_points=20_000,
    difficulty=Difficulty(total=5.0, decay=1.0),
)


# -- arXiv:2503.16209 and https://github.com/Zeppo1994/SparseRecovery ------------------------------

def sparse_recovery(name: str, purpose: str, family: str, dim: int,
                    counts: tuple[tuple[int, int], ...], methods: dict, points) -> Experiment:
    """
    Pairs (J, m) of their tables: hyperbolic cross with radius J (which is the scale here) and m
    samples. The errors are measured in the density of the samples, like there.
    """
    return Experiment(
        name=name, purpose=purpose, families=(family,), scales={dim: tuple(j for j, _ in counts)},
        methods={label: Regression(solver, points, basis, SampleTable(counts),
                                   HyperbolicCrossDictionary())
                 for label, (solver, basis) in methods.items()},
        test_points=points, n_test_points=200_000, n_functions=1)


_OMP = OrthogonalMatchingPursuit(atoms_per_sample=0.25, max_atoms=5000)
_COSAMP = CoSaMP()
_PERIODIC_LASSO = SquareRootLasso(sharpness=1.0, sharpness_exponent=2.0)

SR_BUMP = sparse_recovery(
    "sr-bump", "Function 1 of arXiv:2503.16209 (periodic, d = 5).", "SR_BUMP", 5,
    ((5, 1_000), (8, 5_000), (20, 10_000), (30, 50_000), (60, 100_000)),
    {"OMP": (_OMP, Fourier()), "CoSaMP": (_COSAMP, Fourier()),
     "rLASSO": (_PERIODIC_LASSO, Fourier())}, UNIFORM)
SR_BSPLINES = sparse_recovery(
    "sr-bsplines", "Function 2 of arXiv:2503.16209 (periodic, d = 7).", "SR_BSPLINES", 7,
    ((5, 1_000), (8, 5_000), (20, 10_000)),
    {"OMP": (_OMP, Fourier()), "CoSaMP": (_COSAMP, Fourier()),
     "rLASSO": (SquareRootLasso(regularisation=2.0, sharpness=0.1, sharpness_exponent=1.5),
                Fourier())}, UNIFORM)
SR_QUADRATIC = sparse_recovery(
    "sr-quadratic", "Function 3 of arXiv:2503.16209 (not periodic, d = 6).", "SR_QUADRATIC", 6,
    ((5, 1_000), (10, 5_000), (20, 10_000), (30, 50_000), (50, 100_000)),
    {"OMP": (_OMP, Chebyshev()), "CoSaMP": (_COSAMP, Chebyshev()),
     "rLASSO": (SquareRootLasso(), Chebyshev()), "LS": (LeastSquares(), Chebyshev())}, CHEBYSHEV)
SR_KINK = sparse_recovery(
    "sr-kink", "Function 4 of arXiv:2503.16209 (with kinks, d = 6).", "SR_KINK", 6,
    ((5, 1_000), (8, 5_000), (20, 10_000), (30, 50_000), (60, 100_000)),
    {"OMP": (_OMP, Chebyshev()), "CoSaMP": (_COSAMP, Chebyshev()),
     "rLASSO": (SquareRootLasso(), Chebyshev()), "LS": (LeastSquares(), Chebyshev())}, CHEBYSHEV)

_CROSS = ShiftedCrossDictionary(factor=16.0)


def _joint(solver, basis=Chebyshev(), points=CHEBYSHEV) -> Regression:
    return Regression(solver, points, basis, SparseGridMultiple(1.0), _CROSS)


JOINT = Experiment(
    name="joint",
    purpose="All methods on the functions of both papers, with equally many samples each.",
    methods={"Smolyak": SMOLYAK,
             "LS": Regression(LeastSquares(), CHEBYSHEV, Chebyshev(), SparseGridMultiple(1.0),
                              ShiftedCrossDictionary(factor=0.5)),
             "OMP": _joint(OrthogonalMatchingPursuit(max_atoms=2000)),
             "CoSaMP": _joint(CoSaMP(sparsity_per_sample=0.1)),
             "rLASSO": _joint(SquareRootLasso()),
             "rLASSO cosine": _joint(SquareRootLasso(), Cosine(), UNIFORM)},
    scales={6: (2, 3, 4, 5, 6)},
    families=("SR_QUADRATIC", "SR_KINK", "SR_BUMP", "GAUSSIAN", "CONTINUOUS", "OSCILLATORY",
              "G_FUNCTION", "ZHOU"),
    n_functions=20,
)

EXPERIMENTS = {e.name: e for e in (
    SMOKE, LOW_DIM, LOW_DIM_SPARSE, HIGH_DIM_HARD, HIGH_DIM_EQUAL, HIGH_DIM_DECAY, HIGH_DIM_LARGE,
    SR_BUMP, SR_BSPLINES, SR_QUADRATIC, SR_KINK, JOINT)}
