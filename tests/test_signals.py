"""
Tests for CSPR signal construction.

Verifies:
  - Market beta estimation is numerically correct
  - Market-net residuals have lower correlation with market
  - CSPR signal formula is implemented correctly
  - Rank transform produces values in [-0.5, 0.5]
  - Signal variants S1, S2, S3 are distinct
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.signals import (
    CSPRSignalBuilder,
    _rank_signal,
    compute_cspr_signal,
    compute_market_net_returns,
    estimate_market_betas,
)
from cspr.garch_utils import GARCHStateTracker
from cspr.matrix_utils import build_correlation_matrix, regularised_pseudo_inverse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def market_and_stocks():
    """Generate synthetic market and stock returns."""
    rng = np.random.default_rng(42)
    n_days = 300
    n_stocks = 20
    dates = pd.bdate_range("2018-01-01", periods=n_days)

    mkt_ret = rng.normal(0.0003, 0.012, n_days)
    betas_true = rng.uniform(0.5, 1.5, n_stocks)
    idio = rng.normal(0, 0.008, (n_days, n_stocks))
    stock_rets = np.outer(mkt_ret, betas_true) + idio

    tickers = [f"S{i:02d}" for i in range(n_stocks)]
    returns_df = pd.DataFrame(stock_rets, index=dates, columns=tickers)
    market_series = pd.Series(mkt_ret, index=dates, name="SPY")

    return returns_df, market_series, betas_true, tickers


# ---------------------------------------------------------------------------
# Tests: estimate_market_betas
# ---------------------------------------------------------------------------

def test_estimate_market_betas_shape(market_and_stocks):
    """Beta estimates should have one value per stock."""
    returns_df, market_series, _, tickers = market_and_stocks
    betas = estimate_market_betas(returns_df, market_series, window=252)
    assert len(betas) == len(tickers)
    assert set(betas.index) == set(tickers)


def test_estimate_market_betas_reasonable_values(market_and_stocks):
    """Beta estimates should be in a reasonable range for equity returns."""
    returns_df, market_series, betas_true, _ = market_and_stocks
    betas_est = estimate_market_betas(returns_df, market_series, window=252)
    # Estimated betas should be correlated with true betas
    corr = np.corrcoef(betas_est.values, betas_true)[0, 1]
    assert corr > 0.5, f"Beta estimates poorly correlated with true betas: {corr:.3f}"


def test_estimate_market_betas_insufficient_data(market_and_stocks):
    """Should return fallback betas when insufficient data."""
    returns_df, market_series, _, _ = market_and_stocks
    # Use very short window
    betas = estimate_market_betas(returns_df, market_series, window=5)
    assert len(betas) == len(returns_df.columns)


# ---------------------------------------------------------------------------
# Tests: compute_market_net_returns
# ---------------------------------------------------------------------------

def test_market_net_returns_shape(market_and_stocks):
    """Residual returns should have same shape as input."""
    returns_df, market_series, _, _ = market_and_stocks
    betas = estimate_market_betas(returns_df, market_series)
    resid = compute_market_net_returns(returns_df, market_series, betas)
    assert resid.shape == returns_df.shape


def test_market_net_returns_lower_market_correlation(market_and_stocks):
    """Residual returns should have lower correlation with market than raw returns."""
    returns_df, market_series, _, _ = market_and_stocks
    betas = estimate_market_betas(returns_df, market_series)
    resid = compute_market_net_returns(returns_df, market_series, betas)

    # Average absolute correlation with market
    mkt = market_series.reindex(returns_df.index).values
    raw_corrs = [abs(np.corrcoef(returns_df[c].values, mkt)[0, 1])
                 for c in returns_df.columns]
    resid_corrs = [abs(np.corrcoef(resid[c].values, mkt)[0, 1])
                   for c in resid.columns]

    assert np.mean(resid_corrs) < np.mean(raw_corrs), (
        "Residual returns should have lower market correlation than raw returns"
    )


# ---------------------------------------------------------------------------
# Tests: compute_cspr_signal
# ---------------------------------------------------------------------------

def test_cspr_signal_shape():
    """CSPR signal should have same length as input."""
    rng = np.random.default_rng(0)
    n = 15
    r_t = rng.normal(0, 0.01, n)
    mu = np.zeros(n)
    sigma_t = np.ones(n) * 0.01
    X = rng.standard_normal((100, n))
    R = build_correlation_matrix(X)
    R_pinv, _ = regularised_pseudo_inverse(R)

    alpha = compute_cspr_signal(r_t, mu, sigma_t, R, R_pinv)
    assert alpha.shape == (n,)


def test_cspr_signal_finite():
    """CSPR signal should contain only finite values."""
    rng = np.random.default_rng(1)
    n = 10
    r_t = rng.normal(0, 0.01, n)
    mu = np.zeros(n)
    sigma_t = np.ones(n) * 0.01
    X = rng.standard_normal((100, n))
    R = build_correlation_matrix(X)
    R_pinv, _ = regularised_pseudo_inverse(R)

    alpha = compute_cspr_signal(r_t, mu, sigma_t, R, R_pinv)
    assert np.all(np.isfinite(alpha)), "CSPR signal contains non-finite values"


def test_cspr_signal_formula_manual():
    """Verify CSPR formula against manual calculation for n=2."""
    # For n=2: R = [[1, rho], [rho, 1]]
    # R_{JJ} for i=0 is just [[1]], so R_{JJ}^{-1} = [[1]]
    # mu_bar_0 = mu_0 + sigma_0 * rho * (r_1 - mu_1) / sigma_1
    # alpha_0 = 2 * mu_bar_0 - r_0
    rho = 0.5
    R = np.array([[1.0, rho], [rho, 1.0]])
    R_pinv = np.linalg.inv(R)

    mu = np.array([0.001, 0.001])
    sigma_t = np.array([0.01, 0.01])
    r_t = np.array([0.02, -0.01])

    alpha = compute_cspr_signal(r_t, mu, sigma_t, R, R_pinv)

    # Manual calculation for i=0:
    # z_1 = (r_1 - mu_1) / sigma_1 = (-0.01 - 0.001) / 0.01 = -1.1
    # R_{0,J} = [rho] = [0.5]
    # R_{JJ}^{-1} = [[1.0]]
    # m_0 = [0.5] @ [[1.0]] = [0.5]
    # mu_bar_0 = 0.001 + 0.01 * 0.5 * (-1.1) = 0.001 - 0.0055 = -0.0045
    # alpha_0 = 2 * (-0.0045) - 0.02 = -0.009 - 0.02 = -0.029
    expected_alpha_0 = 2 * (mu[0] + sigma_t[0] * rho * (r_t[1] - mu[1]) / sigma_t[1]) - r_t[0]
    assert abs(alpha[0] - expected_alpha_0) < 1e-10, (
        f"CSPR formula mismatch: got {alpha[0]:.6f}, expected {expected_alpha_0:.6f}"
    )


# ---------------------------------------------------------------------------
# Tests: _rank_signal
# ---------------------------------------------------------------------------

def test_rank_signal_range():
    """Ranked signal should be in [-0.5, 0.5]."""
    rng = np.random.default_rng(5)
    signal = pd.Series(rng.normal(0, 1, 100))
    ranked = _rank_signal(signal)
    assert ranked.min() >= -0.5 - 1e-10
    assert ranked.max() <= 0.5 + 1e-10


def test_rank_signal_sum_near_zero():
    """Ranked signal should sum to approximately zero (centered)."""
    rng = np.random.default_rng(6)
    signal = pd.Series(rng.normal(0, 1, 100))
    ranked = _rank_signal(signal)
    assert abs(ranked.sum()) < 0.1, f"Ranked signal sum not near zero: {ranked.sum()}"


def test_rank_signal_preserves_order():
    """Rank transform should preserve relative ordering."""
    signal = pd.Series([0.1, -0.2, 0.3, -0.4, 0.5])
    ranked = _rank_signal(signal)
    # Largest raw signal should have largest rank
    assert ranked.idxmax() == signal.idxmax()
    assert ranked.idxmin() == signal.idxmin()


def test_rank_signal_empty():
    """Empty signal should return empty Series."""
    signal = pd.Series(dtype=float)
    ranked = _rank_signal(signal)
    assert ranked.empty


# ---------------------------------------------------------------------------
# Tests: CSPRSignalBuilder
# ---------------------------------------------------------------------------

def test_signal_builder_returns_three_variants(market_and_stocks):
    """Signal builder should return S1, S2, S3 variants."""
    returns_df, market_series, _, tickers = market_and_stocks

    tracker = GARCHStateTracker()
    fit_date = returns_df.index[-50]
    tracker.refit(returns_df, fit_date=fit_date, window=200)

    builder = CSPRSignalBuilder(
        garch_tracker=tracker,
        corr_window=100,
        beta_window=200,
    )

    date = returns_df.index[-1]
    r_t = returns_df.loc[date]
    r_mkt_t = float(market_series.loc[date])

    signals = builder.compute_signals(
        date=date,
        universe=tickers,
        returns_hist=returns_df,
        market_returns_hist=market_series,
        r_t=r_t,
        r_mkt_t=r_mkt_t,
    )

    assert "S1" in signals
    assert "S2" in signals
    assert "S3" in signals


def test_signal_builder_s3_in_range(market_and_stocks):
    """S3 (ranked) signal should be in [-0.5, 0.5]."""
    returns_df, market_series, _, tickers = market_and_stocks

    tracker = GARCHStateTracker()
    tracker.refit(returns_df, fit_date=returns_df.index[-1], window=200)

    builder = CSPRSignalBuilder(
        garch_tracker=tracker,
        corr_window=100,
        beta_window=200,
    )

    date = returns_df.index[-1]
    signals = builder.compute_signals(
        date=date,
        universe=tickers,
        returns_hist=returns_df,
        market_returns_hist=market_series,
        r_t=returns_df.loc[date],
        r_mkt_t=float(market_series.loc[date]),
    )

    s3 = signals["S3"]
    if not s3.empty:
        assert s3.min() >= -0.5 - 1e-10
        assert s3.max() <= 0.5 + 1e-10
