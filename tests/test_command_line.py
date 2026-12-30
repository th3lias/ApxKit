import dataclasses
import sys

import pytest

import apxkit.__main__ as command_line
from apxkit.experiments import EXPERIMENTS, SMOKE
from apxkit.report import MAX_METHODS


def run(monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["apxkit", *map(str, arguments)])
    return command_line.main()


@pytest.fixture
def small_experiment(monkeypatch):
    small = dataclasses.replace(SMOKE, name="small", scales={2: (1, 2)}, n_test_points=100,
                                methods={"Smolyak": SMOKE.methods["Smolyak"],
                                         "LS": SMOKE.methods["LS uniform"]})
    monkeypatch.setitem(EXPERIMENTS, "small", small)


def test_list(monkeypatch, capsys):
    assert run(monkeypatch, "list") == 0
    output = capsys.readouterr().out
    assert all(name in output for name in EXPERIMENTS)


def test_run_in_parts_and_report(small_experiment, monkeypatch, tmp_path):
    for shard in ("1/2", "2/2"):
        assert run(monkeypatch, "run", "small", "--results", tmp_path, "--device", "cpu",
                   "--shard", shard) == 0
    rows = (tmp_path / "small/results.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 2 * 4 * 5  # scales, methods, families, functions
    assert run(monkeypatch, "report", "small", "--results", tmp_path) == 0
    for kind in ("absolute", "relative"):
        assert (tmp_path / f"small/figures/{kind}/dim2_ell_2_median.pdf").exists()
        assert (tmp_path / f"small/tables/{kind}/ell_2_median.tex").exists()


def test_log_file(small_experiment, monkeypatch, tmp_path):
    def start(*arguments):
        return run(monkeypatch, "run", "small", "--results", tmp_path, "--device", "cpu", *arguments)
    log = tmp_path / "small/log.txt"
    assert start() == 0
    first = log.read_text()
    assert "small on CPU" in first and "d=2 scale=2 LS GAUSSIAN: median error" in first
    assert "16 of 16 results are available" in first

    assert start() == 0  # a second run is appended
    second = log.read_text()
    assert second.startswith(first) and "already done" in second[len(first):]

    assert start("--shard", "2/3") == 0
    assert "small on CPU" in (tmp_path / "small/log-2-of-3.txt").read_text()
    assert run(monkeypatch, "report", "small", "--results", tmp_path) == 0
    assert log.read_text() == second


@pytest.mark.parametrize("error, status, message",
                         [(KeyboardInterrupt, 130, "the same command continues the run"),
                          (ValueError("reason"), 1, "ValueError: reason")], ids=["user", "error"])
def test_log_file_tells_why_a_run_has_stopped(error, status, message, small_experiment, monkeypatch,
                                              tmp_path):
    def run_experiment(*args):
        raise error
    monkeypatch.setattr(command_line, "run_experiment", run_experiment)
    assert run(monkeypatch, "run", "small", "--results", tmp_path, "--device", "cpu") == status
    assert message in (tmp_path / "small/log.txt").read_text()


@pytest.mark.parametrize("shard", ["0/2", "3/2", "2"])
def test_invalid_shard(shard, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "run", "smoke", "--shard", shard)


def test_out_of_memory_is_reported_and_the_rest_is_computed(small_experiment, monkeypatch, tmp_path):
    from apxkit.methods import Smolyak

    def prepare(*args, **kwargs):
        raise MemoryError
    monkeypatch.setattr(Smolyak, "prepare", prepare)
    assert run(monkeypatch, "run", "small", "--results", tmp_path, "--device", "cpu") == 1
    assert ",LS," in (tmp_path / "small/results.csv").read_text()


@pytest.mark.parametrize("experiment", EXPERIMENTS.values(), ids=EXPERIMENTS)
def test_experiments_are_well_defined(experiment):
    tasks = experiment.tasks()
    assert tasks and all(task.families for task in tasks)
    assert len(experiment.methods) <= MAX_METHODS  # styles in the figures
    configs = [str(task.config(family)) for task in tasks for family in task.families]
    assert len(set(configs)) == len(configs)
