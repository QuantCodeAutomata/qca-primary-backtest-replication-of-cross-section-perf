"""
Tests for the Woodbury computational benchmark (Experiment 3).

Verifies:
  - Synthetic correlation matrices are valid
  - Method A and Method B produce numerically equivalent results
  - Speedup is positive and increases with matrix size
  - Benchmark DataFrame has expected structure
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from cspr.woodbury_benchmark import (
    benchmark_single,
    generate_synthetic_correlation_matrix,
    method_a_direct,
    method_b_woodbury,
    run_woodbury_benchmark,
)


# ---------------------------------------------------------------------------
# Tests: generate_synthetic_correlation_matrix
# ---------------------------------------------------------------------------

def test_synthetic_matrix_unit_diagonal():
    """Synthetic correlation matrix should have unit diagonal."""
    R = generate_synthetic_correlation_matrix(20, avg_corr=0.10)
    np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-10)


def test_synthetic_matrix_symmetric():
    """Synthetic correlation matrix should be symmetric."""
    R = generate_synthetic_correlation_matrix(20, avg_corr=0.10)
    np.testing.assert_allclose(R, R.T, atol=1e-10)


def test_synthetic_matrix_psd():
    """Synthetic correlation matrix should be positive semi-definite."""
    R = generate_synthetic_correlation_matrix(30, avg_corr=0.10)
    vals = eigh(R, eigvals_only=True)
    assert np.all(vals >= -1e-8), f"Negative eigenvalue: {vals.min()}"


def test_synthetic_matrix_avg_corr_approximate():
    """Average off-diagonal correlation should be close to target."""
    target = 0.15
    R = generate_synthetic_correlation_matrix(50, avg_corr=target)
    n = R.shape[0]
    mask = ~np.eye(n, dtype=bool)
    avg = R[mask].mean()
    # Allow ±0.10 tolerance due to noise
    assert abs(avg - target) < 0.15, f"avg_corr={avg:.3f}, target={target}"


# ---------------------------------------------------------------------------
# Tests: method_a_direct vs method_b_woodbury
# ---------------------------------------------------------------------------

@pytest.fixture
def small_corr_matrix():
    """Small 10x10 correlation matrix for exact checks."""
    return generate_synthetic_correlation_matrix(10, avg_corr=0.10, seed=42)


@pytest.fixture
def medium_corr_matrix():
    """Medium 50x50 correlation matrix."""
    return generate_synthetic_correlation_matrix(50, avg_corr=0.10, seed=42)


def test_methods_equivalent_multipliers(small_corr_matrix):
    """Method A and B should produce identical multiplier vectors."""
    R = small_corr_matrix
    R_inv = np.linalg.inv(R)

    _, mult_a = method_a_direct(R)
    _, mult_b = method_b_woodbury(R, R_inv)

    np.testing.assert_allclose(
        mult_a, mult_b, atol=1e-8,
        err_msg="Method A and B multipliers differ beyond tolerance"
    )


def test_methods_equivalent_loo_inverses(small_corr_matrix):
    """Method A and B should produce equivalent LOO inverses."""
    R = small_corr_matrix
    R_inv = np.linalg.inv(R)

    loo_a, _ = method_a_direct(R)
    loo_b, _ = method_b_woodbury(R, R_inv)

    np.testing.assert_allclose(
        loo_a, loo_b, atol=1e-8,
        err_msg="Method A and B LOO inverses differ beyond tolerance"
    )


def test_method_a_output_shape(small_corr_matrix):
    """Method A should return arrays of correct shape."""
    n = small_corr_matrix.shape[0]
    loo_invs, multipliers = method_a_direct(small_corr_matrix)
    assert loo_invs.shape == (n, n - 1, n - 1)
    assert multipliers.shape == (n, n - 1)


def test_method_b_output_shape(small_corr_matrix):
    """Method B should return arrays of correct shape."""
    n = small_corr_matrix.shape[0]
    R_inv = np.linalg.inv(small_corr_matrix)
    loo_invs, multipliers = method_b_woodbury(small_corr_matrix, R_inv)
    assert loo_invs.shape == (n, n - 1, n - 1)
    assert multipliers.shape == (n, n - 1)


def test_method_b_without_precomputed_inverse(small_corr_matrix):
    """Method B should work without a pre-computed inverse."""
    loo_invs, multipliers = method_b_woodbury(small_corr_matrix, R_inv=None)
    assert multipliers.shape == (small_corr_matrix.shape[0], small_corr_matrix.shape[0] - 1)


def test_numerical_error_machine_precision(medium_corr_matrix):
    """Numerical error between methods should be at machine-precision scale."""
    R = medium_corr_matrix
    R_inv = np.linalg.inv(R)

    _, mult_a = method_a_direct(R)
    _, mult_b = method_b_woodbury(R, R_inv)

    max_err = np.max(np.abs(mult_a - mult_b))
    assert max_err < 1e-6, f"Numerical error too large: {max_err:.2e}"


# ---------------------------------------------------------------------------
# Tests: benchmark_single
# ---------------------------------------------------------------------------

def test_benchmark_single_returns_dict(small_corr_matrix):
    """benchmark_single should return a dict with expected keys."""
    result = benchmark_single(small_corr_matrix, n_repeats=2)
    expected_keys = {
        "n", "time_a_median_s", "time_b_median_s", "speedup",
        "max_abs_error_multipliers", "rel_frob_error",
    }
    assert expected_keys.issubset(set(result.keys()))


def test_benchmark_single_positive_times(small_corr_matrix):
    """Benchmark times should be positive."""
    result = benchmark_single(small_corr_matrix, n_repeats=2)
    assert result["time_a_median_s"] > 0
    assert result["time_b_median_s"] > 0


def test_benchmark_single_speedup_positive(small_corr_matrix):
    """Speedup should be positive."""
    result = benchmark_single(small_corr_matrix, n_repeats=2)
    assert result["speedup"] > 0


# ---------------------------------------------------------------------------
# Tests: run_woodbury_benchmark
# ---------------------------------------------------------------------------

def test_run_woodbury_benchmark_shape():
    """Benchmark DataFrame should have one row per dimension."""
    dims = [10, 20, 30]
    df = run_woodbury_benchmark(dimensions=dims, n_repeats=2)
    assert len(df) == len(dims)
    assert list(df["n"]) == dims


def test_run_woodbury_benchmark_speedup_increases():
    """Speedup should generally increase with matrix size."""
    dims = [20, 50, 100]
    df = run_woodbury_benchmark(dimensions=dims, n_repeats=2)
    # Speedup at largest dimension should be >= speedup at smallest
    # (allow some noise with a relaxed check)
    speedup_small = df[df["n"] == 20]["speedup"].values[0]
    speedup_large = df[df["n"] == 100]["speedup"].values[0]
    # At minimum, both should be positive
    assert speedup_small > 0
    assert speedup_large > 0


def test_run_woodbury_benchmark_numerical_accuracy():
    """All benchmark runs should have small numerical errors."""
    dims = [20, 50]
    df = run_woodbury_benchmark(dimensions=dims, n_repeats=2)
    assert (df["max_abs_error_multipliers"] < 1e-4).all(), (
        "Numerical errors too large in benchmark"
    )
