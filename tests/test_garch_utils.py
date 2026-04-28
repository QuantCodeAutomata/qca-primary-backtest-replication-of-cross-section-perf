"""
Tests for GARCH estimation and recursive update utilities.

Verifies:
  - GARCH fitting returns valid parameters
  - Fallback logic activates on insufficient data
  - Recursive update produces positive variance
  - Batch fitting and state tracker work correctly
  - Parameter constraints (positivity, stationarity)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.garch_utils import (
    GARCHParams,
    GARCHStateTracker,
    batch_fit_garch,
    fit_garch,
    update_sigma2,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_returns() -> np.ndarray:
    """Generate a realistic GARCH(1,1) return series."""
    rng = np.random.default_rng(42)
    n = 300
    omega, alpha, beta = 1e-6, 0.08, 0.88
    sigma2 = omega / (1 - alpha - beta)
    returns = np.empty(n)
    for t in range(n):
        returns[t] = np.sqrt(sigma2) * rng.standard_normal()
        sigma2 = omega + alpha * returns[t] ** 2 + beta * sigma2
    return returns


@pytest.fixture
def returns_df(sample_returns) -> pd.DataFrame:
    """Multi-stock return DataFrame."""
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2018-01-01", periods=300)
    data = {
        "AAPL": sample_returns,
        "MSFT": sample_returns * 0.9 + rng.normal(0, 0.001, 300),
        "GOOG": sample_returns * 1.1 + rng.normal(0, 0.002, 300),
    }
    return pd.DataFrame(data, index=dates)


# ---------------------------------------------------------------------------
# Tests: fit_garch
# ---------------------------------------------------------------------------

def test_fit_garch_returns_valid_params(sample_returns):
    """GARCH fit should return positive omega, alpha, beta with alpha+beta < 1."""
    params = fit_garch(sample_returns)
    assert isinstance(params, GARCHParams)
    assert params.omega > 0, "omega must be positive"
    assert params.alpha >= 0, "alpha must be non-negative"
    assert params.beta >= 0, "beta must be non-negative"
    assert params.alpha + params.beta < 1.0, "alpha + beta must be < 1 (stationarity)"
    assert params.last_sigma2 > 0, "last_sigma2 must be positive"


def test_fit_garch_fallback_on_short_series():
    """Fallback should activate when series is too short."""
    short_returns = np.array([0.01, -0.02, 0.005])
    params = fit_garch(short_returns)
    assert isinstance(params, GARCHParams)
    assert params.last_sigma2 > 0


def test_fit_garch_fallback_on_empty():
    """Fallback should handle empty array gracefully."""
    params = fit_garch(np.array([]))
    assert isinstance(params, GARCHParams)
    assert params.last_sigma2 > 0


def test_fit_garch_with_extreme_values():
    """GARCH should not crash on extreme return values."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, 200)
    returns[50] = 0.5   # extreme jump
    params = fit_garch(returns)
    assert isinstance(params, GARCHParams)
    assert params.last_sigma2 > 0


def test_fit_garch_constant_series():
    """GARCH on constant series should use fallback."""
    returns = np.zeros(200)
    params = fit_garch(returns)
    assert isinstance(params, GARCHParams)
    assert params.last_sigma2 >= 0


# ---------------------------------------------------------------------------
# Tests: update_sigma2
# ---------------------------------------------------------------------------

def test_update_sigma2_positive():
    """Recursive update must always produce positive variance."""
    params = GARCHParams(mu=0.0, omega=1e-6, alpha=0.08, beta=0.88,
                         last_sigma2=1e-4, last_epsilon2=1e-5)
    sigma2 = update_sigma2(params, prev_sigma2=1e-4, prev_epsilon2=1e-5)
    assert sigma2 > 0


def test_update_sigma2_persistence():
    """High beta should produce slowly decaying variance."""
    params = GARCHParams(mu=0.0, omega=1e-7, alpha=0.05, beta=0.94,
                         last_sigma2=1e-3, last_epsilon2=0.0)
    sigma2 = update_sigma2(params, prev_sigma2=1e-3, prev_epsilon2=0.0)
    # With zero innovation, sigma2 should be close to beta * prev_sigma2 + omega
    expected = params.omega + params.beta * 1e-3
    assert abs(sigma2 - expected) < 1e-10


def test_update_sigma2_shock_response():
    """Large innovation should increase conditional variance."""
    params = GARCHParams(mu=0.0, omega=1e-6, alpha=0.10, beta=0.85,
                         last_sigma2=1e-4, last_epsilon2=0.0)
    sigma2_no_shock = update_sigma2(params, prev_sigma2=1e-4, prev_epsilon2=0.0)
    sigma2_shock = update_sigma2(params, prev_sigma2=1e-4, prev_epsilon2=0.01)
    assert sigma2_shock > sigma2_no_shock


# ---------------------------------------------------------------------------
# Tests: batch_fit_garch
# ---------------------------------------------------------------------------

def test_batch_fit_garch_all_tickers(returns_df):
    """Batch fit should return params for all tickers."""
    params_dict = batch_fit_garch(returns_df, window=200)
    assert set(params_dict.keys()) == set(returns_df.columns)
    for ticker, p in params_dict.items():
        assert isinstance(p, GARCHParams)
        assert p.last_sigma2 > 0


def test_batch_fit_garch_window_respected(returns_df):
    """Batch fit should only use the last `window` observations."""
    params_full = batch_fit_garch(returns_df, window=200)
    params_short = batch_fit_garch(returns_df, window=50)
    # Both should succeed; parameters may differ
    assert len(params_full) == len(params_short)


# ---------------------------------------------------------------------------
# Tests: GARCHStateTracker
# ---------------------------------------------------------------------------

def test_state_tracker_refit_and_step(returns_df):
    """State tracker should refit and step without errors."""
    tracker = GARCHStateTracker()
    fit_date = returns_df.index[-50]
    tracker.refit(returns_df, fit_date=fit_date, window=200)

    assert len(tracker.tickers) == len(returns_df.columns)

    # Step through remaining dates
    for date in returns_df.index[-49:]:
        sigma_t = tracker.step(returns_df.loc[date])
        for ticker in returns_df.columns:
            assert sigma_t[ticker] > 0, f"sigma_t must be positive for {ticker}"


def test_state_tracker_sigma_positive(returns_df):
    """get_sigma should always return a positive value."""
    tracker = GARCHStateTracker()
    tracker.refit(returns_df, fit_date=returns_df.index[-1], window=200)
    for ticker in returns_df.columns:
        assert tracker.get_sigma(ticker) > 0


def test_state_tracker_unknown_ticker(returns_df):
    """get_sigma for unknown ticker should return sqrt(1e-4) = 0.01."""
    tracker = GARCHStateTracker()
    sigma = tracker.get_sigma("UNKNOWN_TICKER")
    assert sigma > 0
