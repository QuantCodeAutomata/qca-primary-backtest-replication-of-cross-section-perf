"""
Tests for portfolio construction and hedging.

Verifies:
  - Hedged signal is orthogonal to factor exposures
  - Dollar neutrality is enforced (sum of weights ≈ 0)
  - Normalised weights have unit gross exposure
  - Volatility factor returns are computable
  - All 12 variants are produced by PortfolioBuilder
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.portfolio import (
    HEDGE_CONFIGS,
    PortfolioBuilder,
    compute_vol_factor_returns,
    estimate_factor_exposures,
    hedge_signal,
    normalise_weights,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_returns():
    """Generate synthetic stock returns."""
    rng = np.random.default_rng(42)
    n_days = 300
    n_stocks = 30
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    tickers = [f"S{i:02d}" for i in range(n_stocks)]
    data = rng.normal(0, 0.01, (n_days, n_stocks))
    return pd.DataFrame(data, index=dates, columns=tickers)


@pytest.fixture
def synthetic_market(synthetic_returns):
    """Generate synthetic market returns."""
    rng = np.random.default_rng(99)
    return pd.Series(
        rng.normal(0.0003, 0.012, len(synthetic_returns)),
        index=synthetic_returns.index,
        name="SPY",
    )


@pytest.fixture
def synthetic_signal(synthetic_returns):
    """Generate a synthetic alpha signal."""
    rng = np.random.default_rng(7)
    tickers = synthetic_returns.columns.tolist()
    vals = rng.normal(0, 1, len(tickers))
    return pd.Series(vals, index=tickers)


@pytest.fixture
def synthetic_exposures(synthetic_returns):
    """Generate synthetic factor exposures."""
    rng = np.random.default_rng(3)
    tickers = synthetic_returns.columns.tolist()
    return pd.DataFrame(
        {
            "market": rng.uniform(0.5, 1.5, len(tickers)),
            "volatility": rng.uniform(-0.5, 0.5, len(tickers)),
        },
        index=tickers,
    )


# ---------------------------------------------------------------------------
# Tests: hedge_signal
# ---------------------------------------------------------------------------

def test_hedge_h0_dollar_neutral(synthetic_signal, synthetic_exposures):
    """H0 (no factor hedge) should produce dollar-neutral weights."""
    hedged = hedge_signal(synthetic_signal, synthetic_exposures, hedge_factors=[])
    assert abs(hedged.sum()) < 1e-8, f"H0 not dollar-neutral: sum={hedged.sum():.2e}"


def test_hedge_h1_market_neutral(synthetic_signal, synthetic_exposures):
    """H1 (market hedge) should produce market-neutral weights."""
    hedged = hedge_signal(synthetic_signal, synthetic_exposures, hedge_factors=["market"])
    # Dollar neutral
    assert abs(hedged.sum()) < 1e-8
    # Market neutral: w' * beta_market ≈ 0
    mkt_exp = synthetic_exposures.reindex(hedged.index)["market"].values
    market_exposure = float(hedged.values @ mkt_exp)
    assert abs(market_exposure) < 1e-6, f"H1 not market-neutral: {market_exposure:.2e}"


def test_hedge_h3_both_neutral(synthetic_signal, synthetic_exposures):
    """H3 (both hedges) should be neutral to market and volatility."""
    hedged = hedge_signal(synthetic_signal, synthetic_exposures,
                          hedge_factors=["market", "volatility"])
    assert abs(hedged.sum()) < 1e-8

    mkt_exp = synthetic_exposures.reindex(hedged.index)["market"].values
    vol_exp = synthetic_exposures.reindex(hedged.index)["volatility"].values

    assert abs(hedged.values @ mkt_exp) < 1e-6
    assert abs(hedged.values @ vol_exp) < 1e-6


def test_hedge_preserves_length(synthetic_signal, synthetic_exposures):
    """Hedged signal should have same length as input."""
    hedged = hedge_signal(synthetic_signal, synthetic_exposures, hedge_factors=["market"])
    assert len(hedged) == len(synthetic_signal)


# ---------------------------------------------------------------------------
# Tests: normalise_weights
# ---------------------------------------------------------------------------

def test_normalise_weights_unit_gross():
    """Normalised weights should have unit gross exposure."""
    rng = np.random.default_rng(0)
    w = pd.Series(rng.normal(0, 1, 50))
    normed = normalise_weights(w)
    assert abs(normed.abs().sum() - 1.0) < 1e-10


def test_normalise_weights_zero_input():
    """Zero weights should return zero weights."""
    w = pd.Series(np.zeros(10))
    normed = normalise_weights(w)
    assert normed.abs().sum() == 0.0


def test_normalise_weights_preserves_signs():
    """Normalisation should not change the sign of any weight."""
    rng = np.random.default_rng(1)
    w = pd.Series(rng.normal(0, 1, 20))
    normed = normalise_weights(w)
    assert np.all(np.sign(normed.values) == np.sign(w.values))


# ---------------------------------------------------------------------------
# Tests: compute_vol_factor_returns
# ---------------------------------------------------------------------------

def test_vol_factor_returns_length(synthetic_returns):
    """Volatility factor should have same length as input returns."""
    vol_factor = compute_vol_factor_returns(synthetic_returns, vol_lookback=21)
    assert len(vol_factor) == len(synthetic_returns)


def test_vol_factor_returns_finite(synthetic_returns):
    """Non-NaN volatility factor values should be finite."""
    vol_factor = compute_vol_factor_returns(synthetic_returns, vol_lookback=21)
    valid = vol_factor.dropna()
    assert np.all(np.isfinite(valid.values))


# ---------------------------------------------------------------------------
# Tests: estimate_factor_exposures
# ---------------------------------------------------------------------------

def test_factor_exposures_shape(synthetic_returns, synthetic_market):
    """Factor exposures should have shape (n_stocks, n_factors)."""
    vol_factor = compute_vol_factor_returns(synthetic_returns)
    factor_dict = {"market": synthetic_market, "volatility": vol_factor}
    exposures = estimate_factor_exposures(
        synthetic_returns, factor_dict, window=200
    )
    assert exposures.shape[0] == len(synthetic_returns.columns)
    assert "market" in exposures.columns
    assert "volatility" in exposures.columns


# ---------------------------------------------------------------------------
# Tests: PortfolioBuilder
# ---------------------------------------------------------------------------

def test_portfolio_builder_produces_12_variants(
    synthetic_returns, synthetic_market, synthetic_signal
):
    """PortfolioBuilder should produce all 12 strategy variants."""
    vol_factor = compute_vol_factor_returns(synthetic_returns)
    signals = {"S1": synthetic_signal, "S2": synthetic_signal * 0.9, "S3": synthetic_signal * 0.8}

    builder = PortfolioBuilder(vol_lookback=21, exposure_window=200)
    date = synthetic_returns.index[-1]

    weights = builder.build_weights(
        date=date,
        signals=signals,
        returns_hist=synthetic_returns,
        market_returns_hist=synthetic_market,
        vol_factor_hist=vol_factor,
    )

    expected_variants = [f"{s}_{h}" for s in ["S1", "S2", "S3"] for h in ["H0", "H1", "H2", "H3"]]
    for v in expected_variants:
        assert v in weights, f"Missing variant: {v}"


def test_portfolio_builder_unit_gross_exposure(
    synthetic_returns, synthetic_market, synthetic_signal
):
    """All weight vectors should have unit gross exposure."""
    vol_factor = compute_vol_factor_returns(synthetic_returns)
    signals = {"S1": synthetic_signal, "S2": synthetic_signal, "S3": synthetic_signal}

    builder = PortfolioBuilder(vol_lookback=21, exposure_window=200)
    date = synthetic_returns.index[-1]

    weights = builder.build_weights(
        date=date,
        signals=signals,
        returns_hist=synthetic_returns,
        market_returns_hist=synthetic_market,
        vol_factor_hist=vol_factor,
    )

    for variant, w in weights.items():
        if not w.empty:
            gross = w.abs().sum()
            assert abs(gross - 1.0) < 1e-8, f"{variant}: gross exposure = {gross:.6f}"
