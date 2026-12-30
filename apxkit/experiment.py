"""Run many methods on many functions and collect the errors in a table."""

import csv
import gc
import io
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from apxkit.backend import Backend
from apxkit.basis_matrix import BasisMatrix
from apxkit.functions import FAMILIES, Difficulty, draw_functions
from apxkit.index_sets import smolyak_size
from apxkit.methods import Method, PreparedMethod, SampleRule
from apxkit.points import RandomPoints, UniformPoints
from apxkit.store import ResultStore, describe, write_atomically

log = logging.getLogger(__name__)

# Part of every configuration. Increase it when a change of the code changes the results; all
# earlier results are then ignored.
RESULTS_VERSION = 1


@dataclass(frozen=True)
class Experiment:
    """
    All combinations of methods, dimensions, scales and function families.

    :param methods: the methods with the names that are used in tables and plots
    :param scales: the scales for every dimension
    :param families: names from :data:`apxkit.functions.FAMILIES`
    :param max_samples: do not run a method (given by its name) with more samples than this
    :param n_functions: number of random functions per family
    :param n_test_points: number of random points at which the errors are measured; a rule if it
        depends on the dimension and scale
    """

    name: str
    purpose: str
    methods: dict[str, Method]
    scales: dict[int, tuple[int, ...]]
    families: tuple[str, ...]
    max_samples: dict[str, int] = field(default_factory=dict)
    n_functions: int = 50
    difficulty: Difficulty = Difficulty()
    test_points: RandomPoints = UniformPoints()
    n_test_points: int | SampleRule = 50_000
    seed: int = 42
    precision: str = "single"

    def tasks(self) -> list["Task"]:
        """The work in units that share points and matrices."""
        tasks = []
        for dim, scales in self.scales.items():
            families = tuple(name for name in self.families
                             if FAMILIES[name].only_dim in (None, dim))
            for scale in scales:
                for name, method in self.methods.items():
                    samples = getattr(method, "samples", None)
                    if name in self.max_samples and samples is not None \
                            and samples.count(dim, scale) > self.max_samples[name]:
                        continue
                    tasks.append(Task(self, name, method, dim, scale, families))
        return tasks


@dataclass(frozen=True)
class Task:
    """One method for one dimension and scale, applied to all function families."""

    experiment: Experiment
    method_name: str
    method: Method
    dim: int
    scale: int
    families: tuple[str, ...]

    def __str__(self) -> str:
        return f"d={self.dim} scale={self.scale} {self.method_name}"

    def config(self, family: str) -> dict:
        """Everything that influences the result for one family of functions."""
        e = self.experiment
        return {
            "version": RESULTS_VERSION,
            "method": describe(self.method),
            "dim": self.dim,
            "scale": self.scale,
            "family": family,
            "n_functions": e.n_functions,
            "difficulty": describe(e.difficulty),
            "test_points": describe(e.test_points),
            "n_test_points": describe(e.n_test_points),
            "seed": e.seed,
            "precision": e.precision,
        }

    def run(self, store: ResultStore, backend: Backend) -> None:
        """Compute everything that is missing in the store."""
        missing = [f for f in self.families if store.load(self.config(f)) is None]
        if not missing:
            log.info("%s: already done", self)
            return

        e, clock = self.experiment, _Clock(backend)
        prepared = self.method.prepare(self.dim, self.scale, e.seed, backend)
        n_test_points = e.n_test_points
        if isinstance(n_test_points, SampleRule):
            n_test_points = n_test_points.count(self.dim, self.scale)
        test_points = e.test_points.sample(n_test_points, self.dim, e.seed, "test")
        test_matrix = BasisMatrix(test_points, prepared.basis, prepared.index_set, backend)
        setup_seconds = clock.lap()

        # A family is always treated as a whole. If the functions that are solved together
        # depended on what is stored already, so would the rounding errors.
        for family in missing:
            result, seconds = self._run_family(family, prepared, test_points, test_matrix, backend)
            info = {"device": backend.description, "torch": torch.__version__,
                    "setup_seconds": setup_seconds, **seconds}
            if not np.all(np.isfinite(result["ell_2_error"])):
                log.warning("%s %s: the approximation is not finite", self, family)
            store.save(self.config(family), result, info)
            log.info("%s %s: median error %.2e, %.2f s, %d iterations", self, family,
                     np.median(result["ell_2_error"]), sum(seconds.values()), result["iterations"])

    def _run_family(self, family: str, prepared: PreparedMethod, test_points: np.ndarray,
                    test_matrix: BasisMatrix, backend: Backend) -> tuple[dict, dict]:
        e, clock = self.experiment, _Clock(backend)
        functions = draw_functions(family, self.dim, e.n_functions, e.seed, e.difficulty)
        samples = np.stack([f.sample(prepared.points) for f in functions], axis=1)
        truth = np.stack([f(test_points) for f in functions], axis=1)
        sample_seconds = clock.lap()

        approximation = prepared.fit(samples)
        fit_seconds = clock.lap()

        predictions = approximation.evaluate(test_matrix).cpu().numpy().astype(np.float64)
        error, variation = np.abs(predictions - truth), np.abs(truth - truth.mean(axis=0))
        coefficients = approximation.coefficients
        result = {
            "n_samples": len(prepared.points),
            "n_basis": len(prepared.index_set),
            "iterations": approximation.iterations,
            "n_nonzero": torch.count_nonzero(coefficients, dim=0).tolist(),
            "ell_1_error": error.mean(axis=0).tolist(),
            "ell_2_error": np.sqrt(np.square(error).mean(axis=0)).tolist(),
            "ell_infty_error": error.max(axis=0).tolist(),
            "ell_2_variation": np.sqrt(np.square(variation).mean(axis=0)).tolist(),
            "ell_infty_variation": variation.max(axis=0).tolist(),
        }
        return result, {"sample_seconds": sample_seconds, "fit_seconds": fit_seconds,
                        "evaluate_seconds": clock.lap()}


class _Clock:
    def __init__(self, backend: Backend):
        self._cuda = backend.device.type == "cuda"
        self._start = time.perf_counter()

    def lap(self) -> float:
        """Seconds since the last call."""
        if self._cuda:
            torch.cuda.synchronize()
        previous, self._start = self._start, time.perf_counter()
        return round(self._start - previous, 4)


def run_experiment(experiment: Experiment, store: ResultStore, backend: Backend,
                   shard: tuple[int, int] = (0, 1)) -> list[str]:
    """
    Run all missing parts of an experiment, small problems first. So a run can be stopped at any
    time, and what is there is a complete experiment with fewer scales.

    :param shard: (i, n) runs only every n-th task, starting with task i
    :return: the tasks that did not fit into memory
    """
    failed = []
    tasks = sorted(experiment.tasks(), key=lambda task: smolyak_size(task.dim, task.scale))
    for task in tasks[shard[0]::shard[1]]:
        try:
            task.run(store, backend)
        except (torch.OutOfMemoryError, MemoryError):
            log.error("%s: not enough memory, skipped", task)
            failed.append(str(task))
        gc.collect()  # otherwise the matrices of this task may still be in memory during the next
        if backend.device.type == "cuda":
            torch.cuda.empty_cache()
    return failed


# -- tables ---------------------------------------------------------------------------------------

_KEYS = ["dim", "scale", "method", "f_name"]
RESULT_COLUMNS = _KEYS + ["instance", "seed", "n_samples", "n_basis", "iterations", "n_nonzero",
                          "ell_1_error", "ell_2_error", "ell_infty_error",
                          "relative_ell_2_error", "relative_ell_infty_error"]
TIMING_COLUMNS = _KEYS + ["n_functions", "n_samples", "n_basis", "iterations", "setup_seconds",
                          "sample_seconds", "fit_seconds", "evaluate_seconds", "device"]


def write_tables(experiment: Experiment, store: ResultStore, directory: Path) -> tuple[int, int]:
    """
    Write ``results.csv`` and ``timings.csv`` with everything that is available so far.

    The rows are in the order in which the experiment is defined, no matter when and where they
    were computed. ``results.csv`` contains nothing that changes from run to run.

    Relative errors are errors divided by the error of the constant mean(f), i.e. by the norm of
    f - mean(f). The value 1 means that nothing has been learned about the function. (In high
    dimension many functions are almost constant, and errors relative to f itself look much
    better than they are.) They are left out for constant functions.

    In L_2 no constant is better than mean(f). In the maximum norm the best constant is the
    midpoint of the range of f, whose error can be smaller by a factor of up to 2.

    :return: number of finished parts, number of all parts
    """
    records, n_total = [], 0
    for task in experiment.tasks():
        for family in task.families:
            n_total += 1
            record = store.load(task.config(family))
            if record is not None:
                records.append(([task.dim, task.scale, task.method_name, family], record))

    results = (row for keys, record in records for row in _result_rows(keys, record))
    timings = (_timing_row(keys, record) for keys, record in records)
    write_atomically(directory / "results.csv", _csv(RESULT_COLUMNS, results))
    write_atomically(directory / "timings.csv", _csv(TIMING_COLUMNS, timings))
    return len(records), n_total


def _result_rows(keys: list, record: dict) -> Iterator[list]:
    r = record["result"]
    for i in range(len(r["ell_2_error"])):
        relative = []
        for norm in ("ell_2", "ell_infty"):
            error, variation = r[f"{norm}_error"][i], r[f"{norm}_variation"][i]
            relative.append(f"{error / variation:.6e}" if variation else "")
        errors = [f"{r[name][i]:.6e}" for name in ("ell_1_error", "ell_2_error", "ell_infty_error")]
        yield [*keys, i, record["config"]["seed"], r["n_samples"], r["n_basis"], r["iterations"],
               r["n_nonzero"][i], *errors, *relative]


def _timing_row(keys: list, record: dict) -> list:
    r, info = record["result"], record["info"]
    return [*keys, len(r["ell_2_error"]), r["n_samples"], r["n_basis"], r["iterations"],
            *(info[name] for name in TIMING_COLUMNS[-5:])]


def _csv(columns: list[str], rows) -> str:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return text.getvalue()
