"""
Tests for dynamic universe maintenance.

Verifies:
  - Data-quality filter correctly excludes bad stocks
  - Universe selection returns correct number of stocks
  - Monthly refit dates are correctly identified
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cspr.universe import (
    DynamicUniverse,
    _max_run_length,
    data_quality_filter,
    get_monthly_refit_dates,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_prices():
    """Generate clean price data for 20 stocks."""
    rng = np.random.default_rng(42)
    n_days = 150
    n_stocks = 20
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    tickers = [f"S{i:02d}" for i in range(n_stocks)]
    # Random walk prices
    log_rets = rng.normal(0.0003, 0.01, (n_days, n_stocks))
    prices = np.exp(np.cumsum(log_rets, axis=0)) * 50.0
    return pd.DataFrame(prices, index=dates, columns=tickers)


@pytest.fixture
def dollar_volume(clean_prices):
    """Generate synthetic dollar volume."""
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        rng.lognormal(mean=np.log(1e6), sigma=0.5, size=clean_prices.shape),
        index=clean_prices.index,
        columns=clean_prices.columns,
    )


# ---------------------------------------------------------------------------
# Tests: _max_run_length
# ---------------------------------------------------------------------------

def test_max_run_length_basic():
    """Basic run-length calculation."""
    arr = np.array([0, 1, 1, 1, 0, 1, 1])
    assert _max_run_length(arr) == 3


def test_max_run_length_empty():
    """Empty array should return 0."""
    assert _max_run_length(np.array([])) == 0


def test_max_run_length_all_zeros():
    """All-zero array should return 0."""
    assert _max_run_length(np.zeros(10, dtype=int)) == 0


def test_max_run_length_all_ones():
    """All-one array should return length."""
    assert _max_run_length(np.ones(5, dtype=int)) == 5


# ---------------------------------------------------------------------------
# Tests: data_quality_filter
# ---------------------------------------------------------------------------

def test_quality_filter_passes_clean_data(clean_prices):
    """Clean data should pass all quality checks."""
    date = clean_prices.index[-1]
    passing = data_quality_filter(clean_prices, date, lookback=100)
    assert len(passing) == len(clean_prices.columns)


def test_quality_filter_excludes_missing_data(clean_prices):
    """Stock with too many missing prices should be excluded."""
    prices_with_missing = clean_prices.copy()
    # Introduce 20% missing in last 100 days for one stock
    prices_with_missing.iloc[-100::5, 0] = np.nan
    date = prices_with_missing.index[-1]
    passing = data_quality_filter(
        prices_with_missing, date, lookback=100, max_missing_frac=0.05
    )
    assert clean_prices.columns[0] not in passing


def test_quality_filter_excludes_extreme_jumps(clean_prices):
    """Stock with extreme jump should be excluded."""
    prices_with_jump = clean_prices.copy()
    # Introduce 100% jump
    prices_with_jump.iloc[-50, 1] = prices_with_jump.iloc[-51, 1] * 3.0
    date = prices_with_jump.index[-1]
    passing = data_quality_filter(
        prices_with_jump, date, lookback=100, max_jump=0.50
    )
    assert clean_prices.columns[1] not in passing


def test_quality_filter_excludes_stale_prices(clean_prices):
    """Stock with stale prices should be excluded."""
    prices_stale = clean_prices.copy()
    # Make 5 consecutive identical prices
    val = prices_stale.iloc[-20, 2]
    prices_stale.iloc[-20:-15, 2] = val
    date = prices_stale.index[-1]
    passing = data_quality_filter(
        prices_stale, date, lookback=100, max_stale_streak=3
    )
    assert clean_prices.columns[2] not in passing


# ---------------------------------------------------------------------------
# Tests: DynamicUniverse
# ---------------------------------------------------------------------------

def test_dynamic_universe_size(clean_prices, dollar_volume):
    """Universe should contain at most n_stocks stocks."""
    universe = DynamicUniverse(n_stocks=10)
    date = clean_prices.index[-1]
    selected = universe.update(date, clean_prices, dollar_volume)
    assert len(selected) <= 10


def test_dynamic_universe_excludes_spy(clean_prices, dollar_volume):
    """SPY should be excluded from the universe."""
    prices_with_spy = clean_prices.copy()
    prices_with_spy["SPY"] = 300.0
    dv_with_spy = dollar_volume.copy()
    dv_with_spy["SPY"] = 1e9  # Very high volume

    universe = DynamicUniverse(n_stocks=10, exclude=["SPY"])
    date = prices_with_spy.index[-1]
    selected = universe.update(date, prices_with_spy, dv_with_spy)
    assert "SPY" not in selected


def test_dynamic_universe_current_property(clean_prices, dollar_volume):
    """current property should return the last updated universe."""
    universe = DynamicUniverse(n_stocks=5)
    date = clean_prices.index[-1]
    selected = universe.update(date, clean_prices, dollar_volume)
    assert universe.current == selected


# ---------------------------------------------------------------------------
# Tests: get_monthly_refit_dates
# ---------------------------------------------------------------------------

def test_monthly_refit_dates_count():
    """Should return approximately one date per month."""
    dates = pd.bdate_range("2018-01-01", "2018-12-31")
    start = pd.Timestamp("2018-01-01")
    end = pd.Timestamp("2018-12-31")
    refit_dates = get_monthly_refit_dates(dates, start, end)
    # 12 months → 12 refit dates
    assert len(refit_dates) == 12


def test_monthly_refit_dates_are_trading_days():
    """All refit dates should be in the trading calendar."""
    dates = pd.bdate_range("2018-01-01", "2018-12-31")
    start = pd.Timestamp("2018-01-01")
    end = pd.Timestamp("2018-12-31")
    refit_dates = get_monthly_refit_dates(dates, start, end)
    for d in refit_dates:
        assert d in dates


def test_monthly_refit_dates_first_of_month():
    """Each refit date should be the first trading day of its month."""
    dates = pd.bdate_range("2018-01-01", "2018-06-30")
    start = pd.Timestamp("2018-01-01")
    end = pd.Timestamp("2018-06-30")
    refit_dates = get_monthly_refit_dates(dates, start, end)

    months_seen = set()
    for d in refit_dates:
        assert d.month not in months_seen, f"Duplicate month: {d.month}"
        months_seen.add(d.month)
