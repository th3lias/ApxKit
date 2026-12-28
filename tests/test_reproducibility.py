"""Same input, same results.csv, no matter how and in which order it was computed."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from apxkit import (Backend, ChebyshevPoints, CoSaMP, LeastSquares, Legendre,
                    OrthogonalMatchingPursuit, Regression, Smolyak, SmolyakDictionary,
                    SquareRootLasso, UniformPoints)
from apxkit.experiment import Experiment, Task, run_experiment, write_tables
from apxkit.functions import Difficulty
from apxkit.report import write_report
from apxkit.store import ResultStore

LARGE = SmolyakDictionary(extra_scale=1)
EXPERIMENT = Experiment(
    name="test", purpose="",
    methods={
        "Smolyak": Smolyak(),
        "LS": Regression(LeastSquares(), UniformPoints(), Legendre()),
        "LS plain": Regression(LeastSquares(direct=0), ChebyshevPoints(), Legendre(),
                               weighted=True),
        "OMP": Regression(OrthogonalMatchingPursuit(), UniformPoints(), Legendre(), dictionary=LARGE),
        "CoSaMP": Regression(CoSaMP(max_iterations=5), UniformPoints(), Legendre(),
                             dictionary=LARGE),
        "LASSO": Regression(SquareRootLasso(max_iterations=50), UniformPoints(), Legendre(),
                            dictionary=LARGE),
    },
    scales={3: (1, 2, 3), 6: (1, 2)}, families=("GAUSSIAN", "NOISE"),
    n_functions=3, n_test_points=500)


def results(experiment, directory, device="cpu", shards=1) -> bytes:
    store = ResultStore(directory / "store")
    for i in reversed(range(shards)):
        assert run_experiment(experiment, store, Backend.create(device), (i, shards)) == []
    done, total = write_tables(experiment, store, directory)
    assert done == total
    return (directory / "results.csv").read_bytes()


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> dict:
    cache = {}

    def get(device):
        if device not in cache:
            cache[device] = results(EXPERIMENT, tmp_path_factory.mktemp("reference"), device)
        return cache[device]
    return get


def test_same_file_when_computed_again_in_other_order(reference, device, tmp_path):
    assert results(EXPERIMENT, tmp_path, device, shards=3) == reference(device)


def test_results_do_not_depend_on_the_rest_of_the_experiment(reference, device, tmp_path):
    part = dataclasses.replace(EXPERIMENT, scales={6: (2,)}, families=("NOISE",))
    rows = results(part, tmp_path, device).splitlines()[1:]
    assert rows and set(rows) <= set(reference(device).splitlines())


def test_devices_agree_up_to_rounding(reference, tmp_path):
    pytest.importorskip("torch").cuda.is_available() or pytest.skip("needs a GPU")
    cpu, gpu = (np.genfromtxt(reference(d).decode().splitlines(), delimiter=",", names=True,
                              dtype=None, encoding=None) for d in ("cpu", "cuda"))
    direct = [m in ("Smolyak", "LS") for m in cpu["method"]]
    np.testing.assert_allclose(gpu["ell_2_error"][direct], cpu["ell_2_error"][direct], rtol=1e-5)


def test_finished_results_are_not_computed_again(tmp_path, monkeypatch):
    first = results(EXPERIMENT, tmp_path)
    monkeypatch.setattr(Task, "_run_family", None)  # any computation would raise an error
    assert results(EXPERIMENT, tmp_path) == first


def test_interrupted_run_is_continued(reference, tmp_path, monkeypatch):
    original, calls = Task._run_family, []

    def interrupted(self, *args):
        calls.append(self)
        if len(calls) == 9:
            raise KeyboardInterrupt
        return original(self, *args)

    monkeypatch.setattr(Task, "_run_family", interrupted)
    with pytest.raises(KeyboardInterrupt):
        results(EXPERIMENT, tmp_path)
    assert results(EXPERIMENT, tmp_path) == reference("cpu")
    n_results = sum(len(task.families) for task in EXPERIMENT.tasks())
    assert len(calls) == n_results + 1  # only the interrupted part was repeated


@pytest.mark.parametrize("change", [
    {"seed": 1}, {"n_functions": 4}, {"n_test_points": 501}, {"precision": "double"},
    {"test_points": ChebyshevPoints()}, {"difficulty": Difficulty(total=1.0)},
    {"methods": {"LS": Regression(LeastSquares(tolerance=1e-5), UniformPoints(), Legendre())}}])
def test_every_parameter_is_part_of_the_key(change, tmp_path):
    def keys(experiment):
        store = ResultStore(tmp_path)
        return {store.path(task.config("GAUSSIAN")) for task in experiment.tasks()}
    assert not keys(EXPERIMENT) & keys(dataclasses.replace(EXPERIMENT, **change))


def test_seed_changes_the_results(reference, tmp_path):
    assert results(dataclasses.replace(EXPERIMENT, seed=1), tmp_path) != reference("cpu")


def test_points_are_nested():
    for points in (UniformPoints(), ChebyshevPoints()):
        np.testing.assert_array_equal(points.sample(10, 3, 0), points.sample(99, 3, 0)[:10])
        assert not np.array_equal(points.sample(10, 3, 0), points.sample(10, 3, 0, "test"))
        assert not np.array_equal(points.sample(10, 3, 0), points.sample(10, 3, 1))


def test_report(tmp_path):
    methods = {name: EXPERIMENT.methods[name] for name in ("Smolyak", "LS")}
    results(dataclasses.replace(EXPERIMENT, methods=methods, scales={2: (1, 2), 3: (1,), 4: (1,)}),
            tmp_path)
    files = write_report(tmp_path)
    assert files and all(file.exists() for file in files)
    first = {file: file.read_bytes() for file in files}
    write_report(tmp_path)
    assert all(file.read_bytes() == content for file, content in first.items())

    rows = pd.read_csv(tmp_path / "results.csv").query(
        "f_name == 'GAUSSIAN' and dim == 2 and scale == 2 and method == 'Smolyak'")
    noise = set()
    for kind, column in (("absolute", "ell_2_error"), ("relative", "relative_ell_2_error")):
        assert (tmp_path / f"figures/{kind}/dim2_ell_2_median.pdf").exists()
        assert (tmp_path / f"figures/{kind}/scale1_ell_2_median.pdf").exists()
        gaussian, rest = (tmp_path / f"tables/{kind}/ell_2_median.tex").read_text().split("Noise")
        mantissa, exponent = f"{rows[column].median():.2e}".split("e")
        assert rf"{mantissa} \cdot 10^{{{int(exponent)}}}" in gaussian
        noise.add(rest)
    assert len(noise) == 1  # f = 0 has no relative error, both tables show the absolute one


def test_small_problems_come_first(tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(Task, "run", lambda task, *_: order.append((task.dim, task.scale)))
    experiment = dataclasses.replace(EXPERIMENT, scales={10: (1, 3), 30: (1, 2)})
    run_experiment(experiment, ResultStore(tmp_path), Backend.create("cpu"))
    assert list(dict.fromkeys(order)) == [(10, 1), (30, 1), (10, 3), (30, 2)]
