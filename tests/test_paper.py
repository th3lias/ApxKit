"""The experiments of arXiv:2506.24054 must give the published errors, not only similar ones."""

import dataclasses

import numpy as np
import pytest

from apxkit import Backend, paper
from apxkit.experiments import PAPER_HIGH_DIM, PAPER_LOW_DIM
from apxkit.store import ResultStore

# From the CSV files on the branch main: L_2 and maximum error of the last of the 50 functions of
# the family GAUSSIAN. The three dimensions belong to the three runs behind the paper, and before
# d = 3 and d = 12 the old program had already used many random numbers.
PUBLISHED = {
    (3, 2): {"Smolyak": (0.0848862607073396, 0.2442114169119937),
             "LS uniform": (0.1456244175038038, 0.3158944898965984),
             "LS Chebyshev": (0.0600212127990739, 0.2097520778617152)},
    (10, 1): {"Smolyak": (0.0341838613917733, 0.1544283670247458),
              "LS uniform": (0.0342140437984231, 0.156443798855542),
              "LS Chebyshev": (0.1628292483653283, 0.4448301148781623)},
    (12, 1): {"Smolyak": (0.0113492290230123, 0.3252897000137635),
              "LS uniform": (0.0115185135474658, 0.3489337940522164),
              "LS Chebyshev": (0.0127554779326313, 0.3443877875678316)},
}


@pytest.mark.parametrize("dim, scale", PUBLISHED)
def test_published_errors(dim, scale, tmp_path):
    experiment = dataclasses.replace(PAPER_LOW_DIM if dim <= 10 else PAPER_HIGH_DIM,
                                     scales={dim: (scale,)}, families=("GAUSSIAN",))
    store = ResultStore(tmp_path)
    for task in experiment.tasks():
        task.run(store, Backend.create("cpu", experiment.precision))
        result = store.load(task.config("GAUSSIAN"))["result"]
        errors = result["ell_2_error"][-1], result["ell_infty_error"][-1]
        assert errors == pytest.approx(PUBLISHED[dim, scale][task.method_name], rel=1e-10)


def test_points_are_nested_and_do_not_depend_on_the_order_of_the_calls():
    for points in paper.PaperUniformPoints(), paper.PaperChebyshevPoints():
        many = points.sample(200, 4, paper.SEED)
        points.sample(10, 3, paper.SEED)
        np.testing.assert_array_equal(points.sample(50, 4, paper.SEED), many[:50])


def test_uniform_points_are_those_of_numpy():
    expected = np.random.default_rng(paper.SEED).uniform(size=(100, 5))
    np.testing.assert_array_equal(paper.PaperUniformPoints().sample(100, 5, paper.SEED), expected)


def test_what_the_paper_does_not_have_is_refused():
    with pytest.raises(ValueError, match="d = 101"):
        paper.PaperUniformPoints().sample(10, 101, paper.SEED)
    with pytest.raises(ValueError, match="seed 42"):
        paper.PaperParameters().draw("GAUSSIAN", 3, 1, seed=43)
    with pytest.raises(ValueError, match="50 functions"):
        paper.PaperParameters().draw("GAUSSIAN", 3, 51, paper.SEED)
    with pytest.raises(ValueError, match="Chebyshev points"):
        paper.PaperChebyshevPoints().sample(10 ** 6, 2, paper.SEED)
