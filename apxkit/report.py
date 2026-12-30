"""
Figures and LaTeX tables from the CSV files that an experiment writes.

Everything about errors exists twice: in ``absolute`` with the errors themselves, as in
arXiv:2506.24054, and in ``relative`` with the errors divided by those of the constant mean(f),
see :func:`apxkit.experiment.write_tables`.
"""

import itertools
import math
from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullFormatter, NullLocator

from apxkit.functions import FAMILIES
from apxkit.store import write_atomically

# Colours that stay distinguishable for colour-blind readers, in an order that keeps neighbours
# apart; every method has its own marker as well.
_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
_LINES = ["-", "--"]  # after eight methods the colours are used again, with other markers
MAX_METHODS = len(_COLORS) * len(_LINES)
_STYLE = {
    "font.size": 9, "axes.titlesize": 9, "axes.edgecolor": "#b0b0b0", "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "xtick.color": "#666666",
    "ytick.color": "#666666", "text.color": "#191919", "axes.labelcolor": "#191919",
    "lines.linewidth": 1.8, "lines.markersize": 5.5, "legend.frameon": False,
    "pdf.fonttype": 42,
}
_STATISTICS: dict[str, Callable] = {"median": lambda e: e.median(), "worst": lambda e: e.max()}
_NORMS = {"ell_2": "$L_2$", "ell_infty": "max."}
_KINDS = ("absolute", "relative")


def write_report(directory: Path) -> list[Path]:
    """Create all figures and tables for the results in ``directory``."""
    results = pd.read_csv(directory / "results.csv")
    timings = pd.read_csv(directory / "timings.csv")
    if results.empty:
        return []

    matplotlib.use("Agg")
    results["f_name"] = pd.Categorical(results["f_name"], results["f_name"].unique())
    methods = list(results["method"].unique())
    files = []
    with plt.rc_context(_STYLE):
        for kind, norm, statistic in itertools.product(_KINDS, _NORMS, _STATISTICS):
            errors = _summarise(results, kind, norm, statistic)
            files += _error_figures(errors, kind, f"{statistic} {kind} {_NORMS[norm]} error", methods,
                                    directory / "figures" / kind, f"{norm}_{statistic}")
            table = directory / "tables" / kind / f"{norm}_{statistic}.tex"
            write_atomically(table, _latex_table(errors, methods))
            files.append(table)
        files.append(_runtimes(timings, methods, directory / "figures/runtimes"))
    return files


def _summarise(results: pd.DataFrame, kind: str, norm: str, statistic: str) -> pd.DataFrame:
    """
    One error per family, dimension, scale and method.

    There is no relative error if f is constant; the absolute error is used instead.
    """
    error = results[f"{norm}_error"]
    if kind == "relative":
        error = results[f"relative_{norm}_error"].fillna(error)
    keys = ["f_name", "dim", "scale", "method", "n_samples"]
    grouped = results.assign(error=error).groupby(keys, observed=True, sort=False)["error"]
    return _STATISTICS[statistic](grouped).reset_index()


# -- figures --------------------------------------------------------------------------------------

def _error_figures(errors: pd.DataFrame, kind: str, label: str, methods: list[str],
                   directory: Path, name: str) -> list[Path]:
    """Errors over the number of samples for every dimension, and over d for every scale."""
    files = []
    for dim, group in errors.groupby("dim"):
        if group["scale"].nunique() > 1:
            files.append(_small_multiples(
                group, kind, "n_samples", "number of samples", label, methods, f"$d = {dim}$",
                directory / f"dim{dim}_{name}"))
    for scale, group in errors.groupby("scale"):
        if group["dim"].nunique() > 2:
            files.append(_small_multiples(
                group, kind, "dim", "dimension", label, methods, f"scale {scale}",
                directory / f"scale{scale}_{name}"))
    return files


def _small_multiples(errors: pd.DataFrame, kind: str, x: str, x_label: str, y_label: str,
                     methods: list[str], title: str, path: Path) -> Path:
    """One panel per function family, one line per method."""
    families = list(errors["f_name"].unique())
    n_columns = min(4, len(families))
    n_rows = math.ceil(len(families) / n_columns)
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(2.6 * n_columns + 0.6, 2.1 * n_rows + 1),
                                squeeze=False, sharex=True, layout="constrained")
    for axis, family in zip(axes.flat, families):
        panel = errors[errors["f_name"] == family]
        for method in panel["method"].unique():
            line = panel[panel["method"] == method].sort_values(x)
            axis.plot(line[x], line["error"], label=method, **_line_style(methods, method))
        axis.set_yscale("log")
        if x == "n_samples":
            axis.set_xscale("log")
        else:
            axis.xaxis.set_major_locator(FixedLocator(_thin_out(sorted(errors[x].unique()))))
            axis.xaxis.set_minor_locator(NullLocator())
        note = " (absolute)" if kind == "relative" and FAMILIES[family].noise else ""
        axis.set_title(FAMILIES[family].label + note)
    for axis in axes.flat[:len(families)]:
        _label_logarithmic_axes(axis)
    for axis in axes.flat[len(families):]:
        axis.set_visible(False)
    for column in range(n_columns):  # the lowest visible panel of every column
        row = (len(families) - 1 - column) // n_columns
        axes[row, column].tick_params(labelbottom=True)
        axes[row, column].set_xlabel(x_label)
    figure.supylabel(y_label, fontsize=9)
    figure.suptitle(title, fontsize=10, fontweight="bold")
    _legend(figure, methods, set(errors["method"]))
    return _save(figure, path)


def _runtimes(timings: pd.DataFrame, methods: list[str], path: Path) -> Path:
    """Seconds per family of functions over the number of basis functions."""
    timings = timings.assign(seconds=timings["fit_seconds"].clip(lower=1e-3))
    grouped = timings.groupby(["device", "method", "n_basis"], sort=False)["seconds"]
    seconds = grouped.median().reset_index()
    devices = list(seconds["device"].unique())
    figure, axes = plt.subplots(1, len(devices), figsize=(4.2 * len(devices), 3.6), squeeze=False,
                                sharey=True, layout="constrained")
    for axis, device in zip(axes.flat, devices):
        panel = seconds[seconds["device"] == device]
        for method in panel["method"].unique():
            line = panel[panel["method"] == method].sort_values("n_basis")
            axis.plot(line["n_basis"], line["seconds"], **_line_style(methods, method))
        axis.set(xscale="log", yscale="log", title=device, xlabel="number of basis functions")
        _label_logarithmic_axes(axis)
    count = timings["n_functions"].max()
    axes[0, 0].set_ylabel(f"seconds to fit {count} functions")
    _legend(figure, methods, set(seconds["method"]))
    return _save(figure, path)


def _label_logarithmic_axes(axes: plt.Axes) -> None:
    """Label powers of ten or, if fewer than two are visible, some numbers in between as well."""
    for axis, limits in ((axes.xaxis, axes.get_xlim()), (axes.yaxis, axes.get_ylim())):
        if axis.get_scale() != "log":
            continue
        axis.set_minor_formatter(NullFormatter())
        low, high = limits
        exponents = range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1)
        for factors in ((1,), (1, 3), (1, 2, 5), range(1, 10), [1 + i / 10 for i in range(90)]):
            ticks = [f * 10.0 ** e for e in exponents for f in factors if low <= f * 10.0 ** e <= high]
            if len(ticks) >= 2:
                break
        if len(factors) > 1:
            axis.set_major_locator(FixedLocator(_thin_out(ticks)))
            axis.set_major_formatter(LogFormatterSciNotation(minor_thresholds=(math.inf, math.inf)))


def _line_style(methods: list[str], method: str) -> dict:
    index = methods.index(method)
    if index >= MAX_METHODS:
        raise ValueError(f"cannot distinguish more than {MAX_METHODS} methods in one figure")
    group, position = divmod(index, len(_COLORS))
    return {"color": _COLORS[position], "marker": _MARKERS[(position + group) % len(_MARKERS)],
            "linestyle": _LINES[group], "markeredgecolor": "white", "markeredgewidth": 0.6}


def _legend(figure: plt.Figure, methods: list[str], present: set[str]) -> None:
    lines = [plt.Line2D([], [], label=m, **_line_style(methods, m)) for m in methods if m in present]
    n_columns = max(1, int(figure.get_figwidth() / 1.7))
    figure.legend(handles=lines, loc="outside lower center", ncols=min(n_columns, len(lines)))


def _thin_out(ticks: list, limit: int = 6) -> list:
    return ticks[::math.ceil(len(ticks) / limit)]


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=160)
    path = path.with_suffix(".pdf")
    figure.savefig(path, metadata={"CreationDate": None})  # no time stamp: reproducible files
    plt.close(figure)
    return path


# -- tables ---------------------------------------------------------------------------------------

def _latex_table(errors: pd.DataFrame, methods: list[str]) -> str:
    """Rows: family, dimension, scale. Columns: methods. The smallest error is bold."""
    table = errors.pivot_table(index=["f_name", "dim", "scale"], columns="method", values="error",
                               observed=True, sort=False)[methods]
    lines = [r"% needs \usepackage{booktabs, longtable}",
             rf"\begin{{longtable}}{{lrr{'r' * len(methods)}}}", r"\toprule",
             " & ".join(["function", "$d$", "scale", *methods]) + r" \\", r"\midrule", r"\endhead"]
    previous = None
    for (family, dim, scale), row in table.iterrows():
        if previous not in (None, family):
            lines.append(r"\midrule")
        name = FAMILIES[family].label if family != previous else ""
        previous = family
        cells = [_latex_number(value, value == row.min()) for value in row]
        lines.append(" & ".join([name, str(dim), str(scale), *cells]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{longtable}", ""])


def _latex_number(value: float, bold: bool) -> str:
    if math.isnan(value):
        return "--"
    mantissa, exponent = f"{value:.2e}".split("e")
    number = rf"{mantissa} \cdot 10^{{{int(exponent)}}}"
    return rf"$\mathbf{{{number}}}$" if bold else f"${number}$"
