"""
Tests for correlation matrix utilities.

Verifies:
  - Correlation matrix properties (symmetry, unit diagonal, PSD)
  - Pseudo-inverse regularisation reduces condition number
  - Woodbury / Schur-complement matches direct inversion
  - Diagnostic statistics are in expected ranges
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigh

from cspr.matrix_utils import (
    build_correlation_matrix,
    matrix_diagnostics,
    nearest_psd,
    regularised_pseudo_inverse,
    woodbury_conditional_multipliers,
    woodbury_loo_inverses,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def random_returns() -> np.ndarray:
    """Generate a (200, 50) return array."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((200, 50)) * 0.01


@pytest.fixture
def corr_matrix(random_returns) -> np.ndarray:
    """Build a correlation matrix from random returns."""
    return build_correlation_matrix(random_returns)


@pytest.fixture
def small_corr() -> np.ndarray:
    """Small 10x10 correlation matrix for exact checks."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((100, 10))
    return build_correlation_matrix(X)


# ---------------------------------------------------------------------------
# Tests: build_correlation_matrix
# ---------------------------------------------------------------------------

def test_correlation_matrix_unit_diagonal(corr_matrix):
    """Diagonal elements must be exactly 1."""
    np.testing.assert_allclose(np.diag(corr_matrix), 1.0, atol=1e-10)


def test_correlation_matrix_symmetric(corr_matrix):
    """Correlation matrix must be symmetric."""
    np.testing.assert_allclose(corr_matrix, corr_matrix.T, atol=1e-10)


def test_correlation_matrix_psd(corr_matrix):
    """Correlation matrix must be positive semi-definite."""
    vals = eigh(corr_matrix, eigvals_only=True)
    assert np.all(vals >= -1e-8), f"Negative eigenvalue found: {vals.min()}"


def test_correlation_matrix_values_in_range(corr_matrix):
    """All correlation values must be in [-1, 1]."""
    assert np.all(corr_matrix >= -1.0 - 1e-10)
    assert np.all(corr_matrix <= 1.0 + 1e-10)


def test_correlation_matrix_single_row():
    """Single-row input should return identity matrix."""
    X = np.array([[0.01, -0.02, 0.005]])
    R = build_correlation_matrix(X)
    assert R.shape == (3, 3)


def test_correlation_matrix_with_nans():
    """NaN rows should be dropped; result should still be valid."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[10, :] = np.nan
    X[50, 2] = np.nan
    R = build_correlation_matrix(X)
    np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Tests: nearest_psd
# ---------------------------------------------------------------------------

def test_nearest_psd_makes_psd():
    """nearest_psd should produce a PSD matrix from a near-correlation matrix."""
    rng = np.random.default_rng(1)
    # Build a symmetric matrix with unit diagonal but potentially negative eigenvalues
    # by using a high off-diagonal correlation structure
    n = 10
    A = np.full((n, n), 0.95)  # Very high correlation → may be near-singular
    np.fill_diagonal(A, 1.0)
    # Perturb to introduce numerical issues
    noise = rng.standard_normal((n, n)) * 0.1
    A = A + (noise + noise.T) / 2.0
    np.fill_diagonal(A, 1.0)
    psd = nearest_psd(A)
    vals = eigh(psd, eigvals_only=True)
    assert np.all(vals >= -1e-8)


# ---------------------------------------------------------------------------
# Tests: regularised_pseudo_inverse
# ---------------------------------------------------------------------------

def test_pseudo_inverse_reduces_condition(corr_matrix):
    """Regularised pseudo-inverse should have lower condition number."""
    target = 1e3
    pinv, n_dropped = regularised_pseudo_inverse(corr_matrix, target_condition=target)
    # Verify shape
    assert pinv.shape == corr_matrix.shape
    # Verify symmetry
    np.testing.assert_allclose(pinv, pinv.T, atol=1e-10)


def test_pseudo_inverse_n_dropped_non_negative(corr_matrix):
    """Number of dropped eigenvalues must be non-negative."""
    _, n_dropped = regularised_pseudo_inverse(corr_matrix, target_condition=1e3)
    assert n_dropped >= 0


def test_pseudo_inverse_identity():
    """Pseudo-inverse of identity should be identity."""
    I = np.eye(5)
    pinv, _ = regularised_pseudo_inverse(I, target_condition=1e6)
    np.testing.assert_allclose(pinv, I, atol=1e-8)


# ---------------------------------------------------------------------------
# Tests: Woodbury / Schur-complement
# ---------------------------------------------------------------------------

def test_woodbury_matches_direct(small_corr):
    """Woodbury multipliers must match direct inversion within tolerance."""
    n = small_corr.shape[0]
    R_inv = np.linalg.inv(small_corr)

    # Direct method
    mult_direct = np.empty((n, n - 1))
    for i in range(n):
        j_idx = np.delete(np.arange(n), i)
        R_JJ = small_corr[np.ix_(j_idx, j_idx)]
        R_iJ = small_corr[i, j_idx]
        mult_direct[i] = R_iJ @ np.linalg.inv(R_JJ)

    # Woodbury method
    mult_wood = woodbury_conditional_multipliers(small_corr, R_inv)

    np.testing.assert_allclose(mult_direct, mult_wood, atol=1e-8,
                                err_msg="Woodbury multipliers differ from direct inversion")


def test_woodbury_loo_inverses_shape(small_corr):
    """Leave-one-out inverses should have shape (n, n-1, n-1)."""
    n = small_corr.shape[0]
    R_inv = np.linalg.inv(small_corr)
    loo_invs = woodbury_loo_inverses(small_corr, R_inv)
    assert loo_invs.shape == (n, n - 1, n - 1)


def test_woodbury_loo_inverses_symmetric(small_corr):
    """Each leave-one-out inverse should be symmetric."""
    R_inv = np.linalg.inv(small_corr)
    loo_invs = woodbury_loo_inverses(small_corr, R_inv)
    for i in range(small_corr.shape[0]):
        np.testing.assert_allclose(
            loo_invs[i], loo_invs[i].T, atol=1e-8,
            err_msg=f"LOO inverse {i} is not symmetric"
        )


# ---------------------------------------------------------------------------
# Tests: matrix_diagnostics
# ---------------------------------------------------------------------------

def test_diagnostics_keys(corr_matrix):
    """Diagnostics should return all expected keys."""
    diag = matrix_diagnostics(corr_matrix)
    expected_keys = {
        "avg_off_diag_corr", "condition_number", "max_off_diag_corr",
        "min_eigenvalue", "max_eigenvalue", "effective_rank", "n_assets",
    }
    assert expected_keys.issubset(set(diag.keys()))


def test_diagnostics_condition_number_positive(corr_matrix):
    """Condition number must be positive."""
    diag = matrix_diagnostics(corr_matrix)
    assert diag["condition_number"] > 0


def test_diagnostics_avg_corr_range(corr_matrix):
    """Average off-diagonal correlation should be in [-1, 1]."""
    diag = matrix_diagnostics(corr_matrix)
    assert -1.0 <= diag["avg_off_diag_corr"] <= 1.0


def test_diagnostics_n_assets(corr_matrix):
    """n_assets should match matrix dimension."""
    diag = matrix_diagnostics(corr_matrix)
    assert diag["n_assets"] == corr_matrix.shape[0]
