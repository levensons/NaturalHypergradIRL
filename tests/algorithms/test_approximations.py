import math

import pytest
import torch

from src.algorithms.approximations import CBSCFD


@pytest.mark.parametrize("decomposition", ["svd", "qr_svd"])
@pytest.mark.parametrize("n_rows", [3, 4])
def test_cbscfd_condition_numbers(decomposition, n_rows):
    sketch = CBSCFD(8, 3, reg=0.5, decomposition=decomposition)
    rows = torch.diag(torch.tensor([4., 3., 1., 2., 0., 0., 0., 0.]))
    sketch.extend(rows[:n_rows])
    g = torch.ones(8)
    expected = sketch.solve(g)
    assert sketch.condition_numbers is None

    rng_state = torch.get_rng_state()
    actual = sketch.solve(g, compute_condition_numbers=True)
    assert torch.equal(torch.get_rng_state(), rng_state)
    torch.testing.assert_close(actual, expected)
    # Compression subtracts 1 from the squared singular values and adds it to alpha.
    stats = sketch.profiling
    assert stats["ztz_condition_number"] == math.inf
    assert stats["regularized_ztz_condition_number"] == pytest.approx(1 + 15 / 1.5)
    sketch.extend(rows[0])
    assert sketch.condition_numbers is None


def test_cbscfd_zero_sketch_condition_numbers():
    sketch = CBSCFD(8, 3, reg=0.5)
    sketch.solve(torch.ones(8), compute_condition_numbers=True)
    assert sketch.condition_numbers == {
        "ztz_condition_number": math.inf,
        "regularized_ztz_condition_number": 1.0,
    }
    sketch.solve(torch.ones(8))
    assert sketch.condition_numbers is None


def test_cbscfd_solve_shape_and_finiteness():
    torch.manual_seed(0)

    n = 64
    d = 8
    m = 4

    X = torch.randn(n, d)
    g = torch.randn(d)
    reg = 1e-2

    sketch = CBSCFD(d, m, reg, dtype=torch.float32)
    sketch.extend(X)

    solution = sketch.solve(g)

    assert solution.shape == g.shape
    assert torch.isfinite(solution).all()


def test_cbscfd_larger_sketch_improves_approximation():
    torch.manual_seed(0)

    n = 64
    d = 32
    reg = 1e-2

    X = torch.randn(n, d)
    g = torch.randn(d)

    fisher = X.T @ X + reg * torch.eye(d)
    exact_solution = torch.linalg.solve(fisher, g)

    errors = []
    for m in (4, 8, 16):
        sketch = CBSCFD(d, m, reg, dtype=torch.float32)
        sketch.extend(X)
        sketch_solution = sketch.solve(g)

        relative_error = (
            torch.linalg.vector_norm(sketch_solution - exact_solution)
            / torch.linalg.vector_norm(exact_solution)
        )
        errors.append(relative_error.item())

    assert errors[1] <= errors[0]
    assert errors[2] <= errors[1]
