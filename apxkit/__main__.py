"""Command line: ``python -m apxkit --help``."""

import argparse
import logging
import sys
from pathlib import Path

from apxkit.backend import Backend
from apxkit.experiment import Experiment, run_experiment, write_tables
from apxkit.experiments import EXPERIMENTS
from apxkit.report import write_report
from apxkit.store import ResultStore

log = logging.getLogger("apxkit")


def main() -> int:
    arguments = _parse_arguments()
    logging.basicConfig(format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    logging.getLogger("apxkit").setLevel(logging.INFO)  # but not other packages
    if arguments.command == "list":
        for experiment in EXPERIMENTS.values():
            _print_summary(experiment)
        return 0

    experiment = EXPERIMENTS[arguments.experiment]
    directory = arguments.results / experiment.name
    store = ResultStore(arguments.results / "store")
    failed: list[str] = []
    if arguments.command == "run":
        backend = Backend.create(arguments.device, experiment.precision)
        log.info("%s on %s", experiment.name, backend.description)
        failed = run_experiment(experiment, store, backend, arguments.shard)

    n_done, n_total = write_tables(experiment, store, directory)
    log.info("%d of %d results are available, see %s", n_done, n_total, directory)
    if arguments.command == "report":
        log.info("wrote %d figures and tables", len(write_report(directory)))
    for task in failed:
        log.error("not enough memory for %s", task)
    return 1 if failed else 0


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m apxkit", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show all experiments")
    run = commands.add_parser("run", help="compute everything that is missing")
    report = commands.add_parser("report", help="write tables and figures")
    for command in (run, report):
        command.add_argument("experiment", choices=EXPERIMENTS)
        command.add_argument("--results", type=Path, default=Path("results"),
                             help="folder for all results (default: results)")
    run.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    run.add_argument("--shard", type=_shard, default=(0, 1), metavar="I/N",
                     help="run only part I = 1, ..., N of the work, e.g. in a cluster job array")
    return parser.parse_args()


def _shard(text: str) -> tuple[int, int]:
    index, count = map(int, text.split("/"))
    if not 1 <= index <= count:
        raise argparse.ArgumentTypeError("expected I/N with 1 <= I <= N")
    return index - 1, count


def _print_summary(experiment: Experiment) -> None:
    dims, tasks = list(experiment.scales), experiment.tasks()
    n_results = sum(len(task.families) for task in tasks)
    print(f"{experiment.name}\n    {experiment.purpose}\n"
          f"    d = {', '.join(map(str, dims))}; {', '.join(experiment.methods)}; "
          f"{n_results} results\n")


if __name__ == "__main__":
    sys.exit(main())
