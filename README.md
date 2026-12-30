# ApxKit: approximation of functions of many variables

ApxKit computes approximations of functions $f\colon [0,1]^d \to \mathbb{R}$ from function values and compares methods on many test functions. It contains

- [**Smolyak's algorithm**](https://encyclopediaofmath.org/wiki/Smolyak_algorithm): interpolation on sparse grids,
- **least squares** with random points, also for systems that are far too large to be stored,
- **sparse recovery**: orthogonal matching pursuit (OMP), CoSaMP and the square-root LASSO (rLASSO), following [SparseRecovery](https://github.com/Zeppo1994/SparseRecovery) ([arXiv:2503.16209](https://arxiv.org/abs/2503.16209)).

Everything runs on an NVIDIA GPU or on the CPU, and the same input always gives the same `results.csv`.

## Installation

We use [uv](https://docs.astral.sh/uv/). It creates the virtual environment `.venv` with the package versions from `uv.lock`, including PyTorch with CUDA (which also runs without a GPU):

```bash
uv sync --extra test
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -c "import torch; print(torch.cuda.is_available())"    # True if the GPU is used
python -m pytest                          # optional
```

There is no `pip` in this environment. Use `uv pip list` to see the packages, and `uv add <package>` to add one. Without uv, create an environment with Python 3.11 or newer and run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[test]"
```

## Quick start

```python
import numpy as np
from apxkit import Backend, LeastSquares, Legendre, Regression, Smolyak, UniformPoints

def f(x):                                          # x has shape (number of points, d)
    return np.exp(-np.abs(x - 0.3).mean(axis=1))[:, None]

backend = Backend.create()                         # the GPU if there is one
for method in (Smolyak(), Regression(LeastSquares(), UniformPoints(), Legendre())):
    prepared = method.prepare(dim=10, scale=3, seed=42, backend=backend)
    approximation = prepared.fit(f(prepared.points))    # one column per function
    x = UniformPoints().sample(10_000, 10, seed=0, purpose="test")
    print(np.sqrt(np.mean((approximation(x) - f(x)) ** 2)))
```

## Experiments

```bash
python -m apxkit list                     # all experiments
python -m apxkit run smoke                # compute what is missing, write results.csv
python -m apxkit report smoke             # figures and LaTeX tables
```

| Experiment | Question | Dimensions | Time |
|---|---|---|---|
| `smoke` | Does everything work? | 2, 5, 10 | 1 min |
| `high-dim-decay` | High dimension, variable $j$ has an importance of about $1/j$ | 10 to 100 | 12 h |
| `high-dim-equal` | The same, but all variables are equally important | 10 to 100 | 12 h |
| `high-dim-hard` | The same, with functions that get harder with $d$, as in our paper | 10 to 100 | 12 h |
| `high-dim-large` | `high-dim-decay` with up to 2.7 million samples | 20 to 100 | 9 h |
| `low-dim` | Sparse grids vs. random points ([arXiv:2506.24054](https://arxiv.org/abs/2506.24054)) | 2 to 10 | 17 h |
| `paper-low-dim`, `paper-high-dim` | The published experiments with the published points and functions, see [below](#the-published-experiments) | 2 to 10, 11 to 100 | 1 day, 10 h (A100) |
| `low-dim-sparse` | Does sparse recovery beat least squares with the same samples? | 3, 5, 10 | 1 h |
| `joint` | All methods on the functions of both papers, equally many samples | 6 | 3 h |
| `ls-vs-sparse` | Smolyak, LS and weighted LS vs. OMP, CoSaMP and rLASSO, all random methods with the same number of samples (needs a GPU with 16 GB) | 3, 6, 10 | 15 h |
| `omp-combination` | OMP with uniform or Chebyshev points and four dictionaries, as in July 2026; stop it when the results are sufficient | 2 to 10 | 1 year |
| `sr-bump`, `sr-bsplines`, `sr-quadratic`, `sr-kink` | The four examples of [arXiv:2503.16209](https://arxiv.org/abs/2503.16209) | 5, 7, 6, 6 | 2 h together |

The times are for one RTX 2070 with 8 GB, except for the published experiments. Except for `smoke` they are estimates from its largest parts. Most of the time goes into the largest scales, and small problems come first, so the first results are there after minutes.

The definitions are in [`apxkit/experiments.py`](apxkit/experiments.py). An experiment is a list of methods, dimensions, scales and function families; new ones are a few lines.

**Output.** `results/<experiment>/results.csv` has one row per function with the errors $e_1, e_2, e_\infty$ and the relative errors. *Relative* means: divided by the error of the constant function $\mathrm{mean}(f)$. The value 1 thus means that nothing has been learned. (In high dimension many functions are almost constant, and an error relative to the norm of $f$ would look much better than it is.) For $e_2$ this is the best constant; for $e_\infty$ the error of the best constant can be smaller by a factor of up to 2. Run times are in `timings.csv`. Everything that `run` prints is also appended to `log.txt`, or to `log-2-of-8.txt` for a part of the work.

`report` writes all figures and LaTeX tables for both: `figures/absolute` and `tables/absolute` contain the errors themselves, as in our paper, `figures/relative` and `tables/relative` the relative ones.

**Nothing is computed twice.** Every result is a small file in `results/store`, whose name is a hash of everything it depends on. An interrupted run continues where it stopped. Small problems are computed first, so you can also stop on purpose and look at what is there (`report`). Experiments can be extended, and results from several machines are combined by copying the files into one folder. If you change the *code* such that results change, increase `RESULTS_VERSION` in [`apxkit/experiment.py`](apxkit/experiment.py).

**In the background.** A run can take hours. On Windows, this starts it without a window; you can close the terminal, but you have to stay signed in:

```powershell
Start-Process .venv\Scripts\python.exe -ArgumentList "-m apxkit run low-dim" -WindowStyle Hidden
Get-Content results\low-dim\log.txt -Wait -Tail 20    # watch it; Ctrl+C only stops watching
```

On Linux:

```bash
nohup .venv/bin/python -m apxkit run low-dim > /dev/null 2>&1 &
tail -f results/low-dim/log.txt
```

**Cluster.** [`hpc/run.sh`](hpc/run.sh) runs an experiment as a SLURM job array; every job takes a part of the work (`--shard 2/8`).

### The published experiments

`paper-low-dim` and `paper-high-dim` use exactly the points and functions ($c$ and $w$) of the journal version of [arXiv:2506.24054](https://arxiv.org/abs/2506.24054). [`apxkit/paper.py`](apxkit/paper.py) generates them again from the old seed, so they need no files. The results agree with the published errors in at least 6 digits (most of them in 12), unless these are close to rounding errors. Only the noise of the family `NOISE` is new.

```bash
python -m apxkit run paper-low-dim --results results/paper
python -m apxkit run paper-high-dim --results results/paper
python -m validation.paper                                     # compare with the published errors
```

With `--results results/paper` everything is stored in `results/paper/store`, which is the only store that is part of the repository (about 55 MB when both are complete). After the first run nobody has to compute this again: `python -m apxkit report paper-low-dim --results results/paper` writes all tables and figures from the store. Both experiments compute in double precision, for which consumer GPUs are very slow.

To compare another method on the same points and functions, add it to `methods` in `as_published` in [`apxkit/experiments.py`](apxkit/experiments.py), with `PaperUniformPoints()` or `PaperChebyshevPoints()`. Only the new method is computed then.

### Reproducibility

There is no global random state. Every random number is determined by the seed and the *name* of the quantity it is used for (`apxkit/seeding.py`), so results do not depend on the order of the computations, on the other methods, or on how many scales are part of the run. Point sets are nested.

On the same machine `results.csv` is identical byte by byte. Different hardware (CPU or GPU, or two GPU models) or library versions round differently. This changes the direct methods in about the sixth digit; greedy methods can now and then select a different basis function.

## How it works

A method turns function values into coefficients $c$ of $p = \sum_{k \in \Lambda} c_k \, \phi_{k_1} \otimes \dots \otimes \phi_{k_d}$.

| | File | Contents |
|---|---|---|
| where to sample | [`points.py`](apxkit/points.py) | uniform and Chebyshev distributed points |
| basis functions | [`bases.py`](apxkit/bases.py) | Chebyshev, Legendre, cosine, Fourier, hat functions |
| index set $\Lambda$ | [`index_sets.py`](apxkit/index_sets.py) | Smolyak, total degree, hyperbolic crosses |
| the matrix | [`basis_matrix.py`](apxkit/basis_matrix.py) | fast products with $A = (\phi_k(x_i))_{i,k}$ |
| how to solve $Ac \approx b$ | [`solvers/`](apxkit/solvers) | least squares, OMP, CoSaMP, rLASSO |
| sparse grids | [`smolyak.py`](apxkit/smolyak.py) | Smolyak's algorithm |
| all together | [`methods.py`](apxkit/methods.py) | `Smolyak()` and `Regression(solver, points, basis, ...)` |
| test functions | [`functions.py`](apxkit/functions.py) | the [Genz functions](https://www.sfu.ca/~ssurjano/integration.html) and others |
| comparison | [`experiment.py`](apxkit/experiment.py), [`store.py`](apxkit/store.py), [`report.py`](apxkit/report.py) | runs, results, figures |

**Scale.** The effort is given by the scale $s$ of a sparse grid with $N(d, s)$ points. By default, `Regression` uses $2 N(d, s)$ random points, and least squares the same polynomials as the sparse grid.

**Least squares without storing the matrix.** For $d = 10$, $s = 6$ the matrix has $342\,850 \times 171\,425$ entries, 235 GB in single precision. The conjugate gradient method only needs products with $A$ and $A^\top$. Every basis function is a product of two functions that depend on fewer variables, $A_{i,(l,r)} = F_{il} F_{ir}$, and all of these together are a small matrix $F$ (here with 7665 columns). A product with $A$ thus becomes a few products of small dense matrices, which is what GPUs are best at. The splitting is described in [`index_sets.py`](apxkit/index_sets.py). The number of iterations depends on the condition number of $A$. Therefore we use Legendre instead of Chebyshev polynomials: they span the same space, so the approximation is the same, but they are almost orthogonal for uniform points. Small systems are solved directly by a QR factorisation in double precision, like in `lstsq`. The same is done for larger systems (up to $n = 20\,000$) if the iteration is slow, but then only the $n \times n$ matrix $R$ is stored, not $Q$. All this is described in [`least_squares.py`](apxkit/solvers/least_squares.py). Beware of uniform points in dimension 2: for scale 9 the condition number exceeds $10^{16}$, and the solution depends on how the solver treats rounding errors.

**Weights.** For points with density $\rho$, `Regression(..., weighted=True)` multiplies the equations by $\rho^{-1/2}$. For Chebyshev points in high dimension these weights vary so much that only a few samples count (for $d = 50$ about 15 of 10 202). Use uniform points there.

**Sparse recovery** uses a dictionary that is larger than the number of samples, and looks for an approximation with few non-zero coefficients. With the same samples as least squares it can use basis functions that least squares cannot afford. The number of selected functions matters: with too many, OMP reproduces the samples but not the function in between. By default it is at most 10 % of the number of samples.

**Smolyak's algorithm** solves a triangular system along one variable after the other, which takes about a second for $171\,425$ points. The formulas are in the docstring of [`smolyak.py`](apxkit/smolyak.py). See also [High dimensional polynomial interpolation on sparse grids](https://link.springer.com/article/10.1023/A:1018977404843) and [Smolyak's algorithm: A powerful black box for the acceleration of scientific computations](https://arxiv.org/abs/1703.08872).

## Validation

```bash
# published errors of our paper, here for dimension 5 and scale 4
python -m validation.paper 5 4
# original OMP, CoSaMP, rLASSO (which need tqdm)
uv run --with tqdm python -m validation.sparse_recovery ../SparseRecovery
```

The first script computes one part of the [published experiments](#the-published-experiments) and compares every error with the published one, the second one runs the original algorithms on the same samples as ours.

## How to cite 📝

This toolbox was developed as part of a research project at the [Johannes Kepler University Linz](https://www.jku.at/en), Austria, and is intended for educational and research purposes. If you intend to use this toolbox for your own research, please cite the following paper:

```bibtex
@article{EMU2026,
  author  = {Eggl, Jakob and Mindlberger, Elias and Ullrich, Mario},
  title   = {Sparse grids vs. random points for high-dimensional polynomial approximation},
  journal = {Advances in Computational Mathematics},
  year    = {2026},
  volume  = {52},
  number  = {3},
  pages   = {44},
  doi     = {10.1007/s10444-026-10316-5}
}
```

If you have questions, feedback or want to reach out for any other reason, please contact us at

    research (dot) jakob (dot) eggl (at) gmail (dot) com,
    research (at) mindlberger (dot) com,
    mario (dot) ullrich (at) jku (dot) at.
