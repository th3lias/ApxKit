"""
Figures and LaTeX tables from the CSV files that an experiment writes.

They show relative errors: 1 is the error of the best constant.
"""

import math
from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from apxkit.functions import FAMILIES
from apxkit.store import write_atomically

# Colours that stay distinguishable for colour-blind readers, in an order that keeps neighbours
# apart; every method has its own marker as well.
_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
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


def write_report(directory: Path) -> list[Path]:
    """Create all figures and tables for the results in ``directory``."""
    results = pd.read_csv(directory / "results.csv")
    timings = pd.read_csv(directory / "timings.csv")
    if results.empty:
        return []

    matplotlib.use("Agg")
    results["f_name"] = pd.Categorical(results["f_name"], results["f_name"].unique())
    methods = list(results["method"].unique())
    figures, files = directory / "figures", []
    with plt.rc_context(_STYLE):
        for norm in _NORMS:
            for statistic in _STATISTICS:
                errors = _summarise(results, norm, statistic)
                label = f"{statistic} relative {_NORMS[norm]} error"
                for dim, group in errors.groupby("dim"):
                    if group["scale"].nunique() > 1:
                        files.append(_small_multiples(
                            group, "n_samples", "number of samples", label, methods,
                            f"$d = {dim}$", figures / f"dim{dim}_{norm}_{statistic}"))
                for scale, group in errors.groupby("scale"):
                    if group["dim"].nunique() > 2:
                        files.append(_small_multiples(
                            group, "dim", "dimension", label, methods,
                            f"scale {scale}", figures / f"scale{scale}_{norm}_{statistic}"))
        files.append(_runtimes(timings, methods, figures / "runtimes"))
    for norm in _NORMS:
        for statistic in _STATISTICS:
            path = directory / "tables" / f"{norm}_{statistic}.tex"
            write_atomically(path, _latex_table(_summarise(results, norm, statistic), methods))
            files.append(path)
    return files


def _summarise(results: pd.DataFrame, norm: str, statistic: str) -> pd.DataFrame:
    """One relative error per family, dimension, scale and method; absolute if f = 0."""
    error = results[f"relative_{norm}_error"].fillna(results[f"{norm}_error"])
    keys = ["f_name", "dim", "scale", "method", "n_samples"]
    grouped = results.assign(error=error).groupby(keys, observed=True, sort=False)["error"]
    return _STATISTICS[statistic](grouped).reset_index()


# -- figures --------------------------------------------------------------------------------------

def _small_multiples(errors: pd.DataFrame, x: str, x_label: str, y_label: str, methods: list[str],
                     title: str, path: Path) -> Path:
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
        axis.yaxis.set_minor_formatter(NullFormatter())
        note = " (absolute)" if FAMILIES[family].noise else ""
        axis.set_title(FAMILIES[family].label + note)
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
    count = timings["n_functions"].max()
    axes[0, 0].set_ylabel(f"seconds to fit {count} functions")
    _legend(figure, methods, set(seconds["method"]))
    return _save(figure, path)


def _line_style(methods: list[str], method: str) -> dict:
    index = methods.index(method)
    if index >= len(_COLORS):
        raise ValueError(f"cannot distinguish more than {len(_COLORS)} methods in one figure")
    return {"color": _COLORS[index], "marker": _MARKERS[index], "markeredgecolor": "white",
            "markeredgewidth": 0.6}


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
