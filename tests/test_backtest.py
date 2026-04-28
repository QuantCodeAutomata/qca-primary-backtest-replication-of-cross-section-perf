"""
Tests for the CSPR backtest engine.

Verifies:
  - Backtest runs without errors on synthetic data
  - All 12 strategy variants are produced
  - Performance metrics are computed correctly
  - Holding period estimation works
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.backtest import (
    CSPRBacktest,
    compute_holding_period,
    compute_performance_metrics,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_backtest_data():
    """Generate minimal synthetic data for backtest testing."""
    rng = np.random.default_rng(42)
    n_days = 600   # ~2.4 years
    n_stocks = 30
    start_date = "2010-01-01"
    dates = pd.bdate_range(start=start_date, periods=n_days)

    mkt_ret = rng.normal(0.0003, 0.012, n_days)
    betas = rng.uniform(0.5, 1.5, n_stocks)
    idio = rng.normal(0, 0.01, (n_days, n_stocks))
    stock_rets = np.outer(mkt_ret, betas) + idio

    tickers = [f"STK{i:03d}" for i in range(n_stocks)]
    prices_arr = np.exp(np.cumsum(stock_rets, axis=0)) * 50.0
    prices = pd.DataFrame(prices_arr, index=dates, columns=tickers)
    prices["SPY"] = np.exp(np.cumsum(mkt_ret)) * 300.0

    dv_arr = rng.lognormal(mean=np.log(1e6), sigma=0.5, size=(n_days, n_stocks))
    dollar_volume = pd.DataFrame(dv_arr * prices_arr, index=dates, columns=tickers)

    return prices, dollar_volume


# ---------------------------------------------------------------------------
# Tests: compute_performance_metrics
# ---------------------------------------------------------------------------

def test_performance_metrics_keys():
    """Metrics dict should contain all expected keys."""
    rng = np.random.default_rng(0)
    rets = pd.Series(rng.normal(0.001, 0.01, 252))
    metrics = compute_performance_metrics(rets)
    expected = {"sharpe_ratio", "annualised_return", "annualised_vol",
                "max_drawdown", "return_per_trade", "n_trades"}
    assert expected.issubset(set(metrics.keys()))


def test_performance_metrics_sharpe_positive_for_positive_returns():
    """Positive mean returns should yield positive Sharpe ratio."""
    rets = pd.Series(np.ones(252) * 0.001)
    metrics = compute_performance_metrics(rets)
    assert metrics["sharpe_ratio"] > 0


def test_performance_metrics_max_drawdown_non_positive():
    """Max drawdown should be <= 0."""
    rng = np.random.default_rng(1)
    rets = pd.Series(rng.normal(0.001, 0.01, 252))
    metrics = compute_performance_metrics(rets)
    assert metrics["max_drawdown"] <= 0


def test_performance_metrics_empty_series():
    """Empty series should return NaN metrics."""
    rets = pd.Series(dtype=float)
    metrics = compute_performance_metrics(rets)
    assert np.isnan(metrics["sharpe_ratio"])


def test_performance_metrics_single_point():
    """Single-point series should return NaN metrics."""
    rets = pd.Series([0.01])
    metrics = compute_performance_metrics(rets)
    assert np.isnan(metrics["sharpe_ratio"])


def test_performance_metrics_annualisation():
    """Annualised return should be approximately 252 * daily mean."""
    daily_mean = 0.001
    rets = pd.Series(np.ones(252) * daily_mean)
    metrics = compute_performance_metrics(rets)
    assert abs(metrics["annualised_return"] - daily_mean * 252) < 1e-6


# ---------------------------------------------------------------------------
# Tests: compute_holding_period
# ---------------------------------------------------------------------------

def test_holding_period_positive():
    """Holding period should be positive for non-trivial weight changes."""
    rng = np.random.default_rng(2)
    tickers = [f"S{i}" for i in range(10)]
    weights_history = [
        pd.Series(rng.normal(0, 1, 10), index=tickers)
        for _ in range(50)
    ]
    hp = compute_holding_period(weights_history)
    assert hp > 0


def test_holding_period_empty():
    """Empty history should return NaN."""
    hp = compute_holding_period([])
    assert np.isnan(hp)


def test_holding_period_single():
    """Single weight vector should return NaN."""
    w = pd.Series([0.1, -0.1, 0.0])
    hp = compute_holding_period([w])
    assert np.isnan(hp)


def test_holding_period_constant_weights():
    """Constant weights (zero turnover) should return NaN or very large value."""
    w = pd.Series([0.5, -0.5])
    weights_history = [w.copy() for _ in range(10)]
    hp = compute_holding_period(weights_history)
    # Zero turnover → infinite holding period (NaN)
    assert np.isnan(hp) or hp > 1000


# ---------------------------------------------------------------------------
# Tests: CSPRBacktest (integration)
# ---------------------------------------------------------------------------

def test_backtest_runs_without_error(synthetic_backtest_data):
    """Backtest should complete without raising exceptions."""
    prices, dollar_volume = synthetic_backtest_data

    backtest = CSPRBacktest(
        prices=prices,
        dollar_volume=dollar_volume,
        spy_ticker="SPY",
        eval_start="2011-01-01",
        eval_end="2011-06-30",  # Short period for speed
        n_stocks=20,
        garch_window=100,
        corr_window=100,
        beta_window=150,
        exposure_window=150,
        vol_lookback=10,
    )

    returns_dict = backtest.run()
    assert isinstance(returns_dict, dict)


def test_backtest_produces_12_variants(synthetic_backtest_data):
    """Backtest should produce all 12 strategy variants."""
    prices, dollar_volume = synthetic_backtest_data

    backtest = CSPRBacktest(
        prices=prices,
        dollar_volume=dollar_volume,
        spy_ticker="SPY",
        eval_start="2011-01-01",
        eval_end="2011-03-31",
        n_stocks=20,
        garch_window=100,
        corr_window=100,
        beta_window=150,
        exposure_window=150,
        vol_lookback=10,
    )

    returns_dict = backtest.run()
    expected = [f"{s}_{h}" for s in ["S1", "S2", "S3"] for h in ["H0", "H1", "H2", "H3"]]
    for v in expected:
        assert v in returns_dict, f"Missing variant: {v}"


def test_backtest_returns_are_finite(synthetic_backtest_data):
    """All non-empty return series should contain only finite values."""
    prices, dollar_volume = synthetic_backtest_data

    backtest = CSPRBacktest(
        prices=prices,
        dollar_volume=dollar_volume,
        spy_ticker="SPY",
        eval_start="2011-01-01",
        eval_end="2011-03-31",
        n_stocks=20,
        garch_window=100,
        corr_window=100,
        beta_window=150,
        exposure_window=150,
        vol_lookback=10,
    )

    returns_dict = backtest.run()
    for variant, rets in returns_dict.items():
        if not rets.empty:
            assert np.all(np.isfinite(rets.values)), (
                f"Non-finite returns in {variant}"
            )
