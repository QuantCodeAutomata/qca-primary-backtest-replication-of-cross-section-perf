"""
Tests for the matrix diagnostics module (Experiment 2).

Verifies:
  - Raw and residual matrices are computed correctly
  - Residual matrix has lower average correlation than raw matrix
  - Diagnostic statistics are in expected ranges
  - Heatmap generation does not raise errors
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.diagnostics import (
    compute_raw_and_residual_matrices,
    plot_correlation_heatmaps,
    run_matrix_diagnostics,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_stock_data():
    """Generate synthetic stock and market returns."""
    rng = np.random.default_rng(42)
    n_days = 400
    n_stocks = 30
    dates = pd.bdate_range("2017-01-01", periods=n_days)
    tickers = [f"S{i:02d}" for i in range(n_stocks)]

    mkt_ret = rng.normal(0.0003, 0.012, n_days)
    betas = rng.uniform(0.5, 1.5, n_stocks)
    idio = rng.normal(0, 0.008, (n_days, n_stocks))
    stock_rets = np.outer(mkt_ret, betas) + idio

    returns_df = pd.DataFrame(stock_rets, index=dates, columns=tickers)
    market_series = pd.Series(mkt_ret, index=dates, name="SPY")

    return returns_df, market_series, tickers


# ---------------------------------------------------------------------------
# Tests: compute_raw_and_residual_matrices
# ---------------------------------------------------------------------------

def test_raw_and_residual_matrices_shape(synthetic_stock_data):
    """Both matrices should be square with correct dimension."""
    returns_df, market_series, tickers = synthetic_stock_data
    date = returns_df.index[-1]

    R_raw, R_resid, cols = compute_raw_and_residual_matrices(
        returns_df, market_series, date, window=200, beta_window=252
    )

    n = len(cols)
    assert R_raw.shape == (n, n)
    assert R_resid.shape == (n, n)


def test_raw_matrix_unit_diagonal(synthetic_stock_data):
    """Raw correlation matrix should have unit diagonal."""
    returns_df, market_series, _ = synthetic_stock_data
    date = returns_df.index[-1]
    R_raw, _, _ = compute_raw_and_residual_matrices(
        returns_df, market_series, date, window=200
    )
    np.testing.assert_allclose(np.diag(R_raw), 1.0, atol=1e-10)


def test_residual_matrix_unit_diagonal(synthetic_stock_data):
    """Residual correlation matrix should have unit diagonal."""
    returns_df, market_series, _ = synthetic_stock_data
    date = returns_df.index[-1]
    _, R_resid, _ = compute_raw_and_residual_matrices(
        returns_df, market_series, date, window=200
    )
    np.testing.assert_allclose(np.diag(R_resid), 1.0, atol=1e-10)


def test_residual_lower_avg_corr_than_raw(synthetic_stock_data):
    """Residual matrix should have lower average off-diagonal correlation."""
    returns_df, market_series, _ = synthetic_stock_data
    date = returns_df.index[-1]

    R_raw, R_resid, _ = compute_raw_and_residual_matrices(
        returns_df, market_series, date, window=200
    )

    n = R_raw.shape[0]
    mask = ~np.eye(n, dtype=bool)
    avg_raw = R_raw[mask].mean()
    avg_resid = R_resid[mask].mean()

    assert avg_resid < avg_raw, (
        f"Residual avg corr ({avg_resid:.4f}) should be < raw avg corr ({avg_raw:.4f})"
    )


# ---------------------------------------------------------------------------
# Tests: run_matrix_diagnostics
# ---------------------------------------------------------------------------

def test_run_diagnostics_returns_dataframe(synthetic_stock_data):
    """run_matrix_diagnostics should return a DataFrame."""
    returns_df, market_series, _ = synthetic_stock_data
    dates = [returns_df.index[-1]]

    df = run_matrix_diagnostics(returns_df, market_series, dates, window=200)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 1


def test_run_diagnostics_columns(synthetic_stock_data):
    """Diagnostics DataFrame should have expected columns."""
    returns_df, market_series, _ = synthetic_stock_data
    dates = [returns_df.index[-1]]

    df = run_matrix_diagnostics(returns_df, market_series, dates, window=200)
    expected_cols = {
        "date", "raw_avg_corr", "raw_cond", "resid_avg_corr", "resid_cond"
    }
    assert expected_cols.issubset(set(df.columns))


def test_run_diagnostics_condition_numbers_positive(synthetic_stock_data):
    """Condition numbers should be positive."""
    returns_df, market_series, _ = synthetic_stock_data
    dates = [returns_df.index[-1]]

    df = run_matrix_diagnostics(returns_df, market_series, dates, window=200)
    assert (df["raw_cond"] > 0).all()
    assert (df["resid_cond"] > 0).all()


def test_run_diagnostics_raw_cond_higher_than_resid(synthetic_stock_data):
    """Raw matrix should generally have higher condition number than residual."""
    returns_df, market_series, _ = synthetic_stock_data
    dates = [returns_df.index[-1]]

    df = run_matrix_diagnostics(returns_df, market_series, dates, window=200)
    # This is the paper's main claim
    assert df["raw_cond"].mean() > df["resid_cond"].mean(), (
        "Raw condition number should exceed residual condition number"
    )


# ---------------------------------------------------------------------------
# Tests: plot_correlation_heatmaps
# ---------------------------------------------------------------------------

def test_plot_heatmaps_no_error(synthetic_stock_data):
    """Heatmap generation should not raise errors."""
    returns_df, market_series, tickers = synthetic_stock_data
    date = returns_df.index[-1]

    R_raw, R_resid, cols = compute_raw_and_residual_matrices(
        returns_df, market_series, date, window=200
    )

    import matplotlib.pyplot as plt
    fig = plot_correlation_heatmaps(R_raw, R_resid, cols)
    assert fig is not None
    plt.close("all")
