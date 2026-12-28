import numpy as np
import pytest
import torch

from apxkit.backend import Backend
from apxkit.bases import Chebyshev, Legendre
from apxkit.basis_matrix import BasisMatrix
from apxkit.index_sets import SmolyakSet
from apxkit.points import ChebyshevPoints, UniformPoints
from apxkit.seeding import uniforms
from apxkit.solvers import CoSaMP, LeastSquares, OrthogonalMatchingPursuit, SquareRootLasso

PLAIN = LeastSquares(always_factorise=0, never_factorise=0)


def problem(backend, dim, scale, n_samples, basis=Chebyshev(), points=ChebyshevPoints(),
            weighted=False):
    x = points.sample(n_samples, dim, seed=1)
    weights = points.weights(x) if weighted else None
    return BasisMatrix(x, basis, SmolyakSet(dim, scale), backend, weights)


def solve(solver, matrix, values):
    return solver.solve(matrix, matrix.backend.tensor(values, torch.float64))


def exact_solution(matrix, values):
    dense = matrix.in_double_precision.dense().cpu().numpy()
    return dense, np.linalg.lstsq(dense, values, rcond=None)[0]


def sparse_coefficients(n, count, n_functions):
    """Random coefficients +-(1 ... 2), different positions for every function."""
    x = np.zeros((n, n_functions))
    for j in range(n_functions):
        positions = np.argsort(uniforms((n,), j, "positions"))[:count]
        u = uniforms((count,), j, "values")
        x[positions, j] = np.sign(u - 0.5) * (1 + u)
    return x


@pytest.mark.parametrize("solver", [LeastSquares(), PLAIN], ids=["factorised", "plain"])
def test_least_squares(solver, backend):
    matrix = problem(backend, 4, 3, 300, Legendre(), weighted=True)
    values = uniforms((300, 4), 0, "values")
    dense, expected = exact_solution(matrix, values)
    solution = solve(solver, matrix, values)
    error = dense @ (solution.coefficients.cpu().numpy() - expected)
    assert np.linalg.norm(error) < 1e-5 * np.linalg.norm(values)
    assert solution.iterations < 100


def test_least_squares_with_large_condition_number(device):
    # Uniform points in low dimension; needs double precision throughout.
    matrix = problem(Backend.create(device), 2, 6, 700, Legendre(), UniformPoints())
    values = np.exp(uniforms((700, 1), 0, "values"))
    dense, expected = exact_solution(matrix, values)
    assert np.linalg.cond(dense) > 1e3
    coefficients = solve(LeastSquares(), matrix, values).coefficients.cpu().numpy()
    np.testing.assert_allclose(coefficients, expected, rtol=0, atol=1e-8 * np.abs(expected).max())


def test_least_squares_does_not_stop_early_with_huge_weights(device):
    # The squares of these weights exceed the range of single precision.
    matrix = problem(Backend.create(device), 50, 1, 202, Legendre(), weighted=True)
    scaled = BasisMatrix(matrix._points, matrix.basis, matrix.index_set, matrix.backend,
                         1e14 * matrix._weights / matrix._weights.max())
    values = scaled._weights[:, None] * np.cos(scaled._points.sum(axis=1, keepdims=True))
    dense, expected = exact_solution(scaled, values)
    coefficients = solve(PLAIN, scaled, values).coefficients.double().cpu().numpy()
    smallest = np.linalg.norm(values - dense @ expected)
    assert np.linalg.norm(values - dense @ coefficients) < 1.01 * smallest


@pytest.mark.parametrize("tolerance", [1e-6, 1e-12])
def test_iteration_stops_at_the_limit_of_the_precision(tolerance, device):
    # Functions converge at different times. If a function is iterated further after that (or if
    # the tolerance cannot be reached), rounding errors accumulate and the solution is destroyed.
    matrix = problem(Backend.create(device), 5, 3, 482, Legendre(), UniformPoints())
    x = matrix._points
    values = np.stack([np.cos(k * x.sum(axis=1)) for k in range(1, 9)]
                      + [np.full(len(x), 1.0), x[:, 0] * x[:, 1]], axis=1)
    dense, expected = exact_solution(matrix, values)
    solver = LeastSquares(tolerance, max_iterations=1000, always_factorise=0, never_factorise=0)
    solution = solve(solver, matrix, values)
    assert solution.converged and solution.iterations < 300
    error = dense @ (solution.coefficients.double().cpu().numpy() - expected)
    assert np.all(np.linalg.norm(error, axis=0) < 1e-5 * np.linalg.norm(values, axis=0))


@pytest.mark.parametrize("solver", [OrthogonalMatchingPursuit(), CoSaMP(sparsity_per_sample=0.1)],
                         ids=lambda s: type(s).__name__)
def test_greedy_methods_recover_sparse_functions(solver, backend):
    matrix = problem(backend, 8, 3, 300)  # 849 functions, i.e. underdetermined
    x = sparse_coefficients(matrix.shape[1], 15, 3)
    solution = solve(solver, matrix, matrix.dense().double().cpu().numpy() @ x)
    np.testing.assert_allclose(solution.coefficients.cpu().numpy(), x, atol=1e-4)


def test_omp_selects_one_function_per_step_and_reduces_the_residual(backend):
    matrix = problem(backend, 5, 2, 200)
    values = uniforms((200, 3), 0, "values")
    norms = []
    for count in (1, 5, 20):
        solver = OrthogonalMatchingPursuit(max_atoms=count)
        solution = solve(solver, matrix, values)
        assert torch.all(torch.count_nonzero(solution.coefficients, dim=0) == count)
        residual = values - matrix.forward(solution.coefficients).cpu().numpy()
        norms.append(np.linalg.norm(residual))
    assert norms == sorted(norms, reverse=True)


def test_omp_handles_linearly_dependent_columns(device):
    # More functions than samples and no sparsity: the selected columns become dependent.
    matrix = problem(Backend.create(device), 3, 4, 40)
    solver = OrthogonalMatchingPursuit(tolerance=0, atoms_per_sample=1)
    solution = solve(solver, matrix, uniforms((40, 2), 0, "values"))
    assert torch.all(torch.isfinite(solution.coefficients))


def test_square_root_lasso_is_optimal(backend):
    matrix = problem(backend, 6, 2, 60)
    values = uniforms((60, 2), 0, "values")
    solver = SquareRootLasso(regularisation=1.5, max_iterations=20000)
    x = solve(solver, matrix, values).coefficients.double().cpu().numpy()
    dense = matrix.in_double_precision.dense().cpu().numpy()
    residual = values - dense @ x
    norm = np.linalg.norm(residual, axis=0)
    primal = norm + 1.5 * np.abs(x).sum(axis=0)
    # Every y with |y| <= 1 and |A^T y| <= lambda gives a lower bound <y, b> for the minimum.
    y = residual / norm
    y /= np.maximum(1, np.abs(dense.T @ y).max(axis=0) / 1.5)
    assert np.all(primal - np.sum(y * values, axis=0) < 1e-2 * np.linalg.norm(values, axis=0))
    assert np.all(np.count_nonzero(x, axis=0) < 60)


@pytest.mark.parametrize("solver", [LeastSquares(), PLAIN, OrthogonalMatchingPursuit(max_atoms=10),
                                    CoSaMP(sparsity_per_sample=0.1), SquareRootLasso()], ids=repr)
def test_scaling_and_zero_functions(solver, device):
    matrix = problem(Backend.create(device), 3, 2, 60, Legendre())
    values = uniforms((60, 1), 0, "values") - 0.5
    x = solve(solver, matrix, np.hstack([values, 1e6 * values, 0 * values])).coefficients
    np.testing.assert_allclose(x[:, 1].cpu().numpy(), 1e6 * x[:, 0].cpu().numpy(), rtol=1e-2,
                               atol=1e6 * 1e-3 * x[:, 0].abs().max().item())
    assert torch.all(x[:, 2] == 0)
