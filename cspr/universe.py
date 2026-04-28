"""
Dynamic universe maintenance.

Implements:
  - Point-in-time liquidity ranking to select the 100 most traded US stocks
  - 100-day data-quality filter (missing prices, stale prices, extreme jumps)
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data-quality filter
# ---------------------------------------------------------------------------

def data_quality_filter(
    prices: pd.DataFrame,
    date: pd.Timestamp,
    lookback: int = 100,
    max_missing_frac: float = 0.05,
    max_jump: float = 0.50,
    max_stale_streak: int = 3,
) -> List[str]:
    """
    Apply a 100-day data-quality screen and return tickers that pass.

    Exclusion rules (documented):
      1. More than `max_missing_frac` of prices missing in the last `lookback` days.
      2. Any single-day log return exceeding `max_jump` in absolute value
         (extreme jump / bad print).
      3. Any streak of `max_stale_streak` or more consecutive identical prices
         (stale price).

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close price DataFrame (dates x tickers).
    date : pd.Timestamp
        Reference date (inclusive).
    lookback : int
        Number of trading days to inspect.
    max_missing_frac : float
        Maximum fraction of missing prices allowed.
    max_jump : float
        Maximum absolute log return allowed (e.g. 0.50 = 50%).
    max_stale_streak : int
        Maximum allowed consecutive identical prices.

    Returns
    -------
    list of str
        Tickers that pass all quality checks.
    """
    hist = prices.loc[:date].tail(lookback)
    passing: List[str] = []

    for col in hist.columns:
        series = hist[col]

        # Rule 1: missing fraction
        missing_frac = series.isna().mean()
        if missing_frac > max_missing_frac:
            continue

        # Fill forward for stale-price check (only for that check)
        filled = series.ffill()

        # Rule 2: extreme jumps
        log_rets = np.log(filled / filled.shift(1)).dropna()
        if (log_rets.abs() > max_jump).any():
            continue

        # Rule 3: stale prices (consecutive identical values)
        diffs = filled.diff().fillna(1.0)
        stale_streak = (diffs == 0).astype(int)
        # Compute run lengths
        max_run = _max_run_length(stale_streak.values)
        if max_run >= max_stale_streak:
            continue

        passing.append(col)

    return passing


def _max_run_length(arr: np.ndarray) -> int:
    """Return the maximum run length of 1s in a binary array."""
    if len(arr) == 0:
        return 0
    max_run = 0
    current = 0
    for v in arr:
        if v == 1:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return max_run


# ---------------------------------------------------------------------------
# Dynamic universe selection
# ---------------------------------------------------------------------------

class DynamicUniverse:
    """
    Maintains a dynamic daily universe of the N most liquid US stocks.

    Liquidity is measured as trailing average daily dollar volume (ADV)
    over a documented lookback window.  The universe is updated on each
    rebalance date (first trading day of each calendar month).

    Parameters
    ----------
    n_stocks : int
        Target universe size (default 100).
    adv_lookback : int
        Lookback window for ADV calculation in trading days (default 63).
    quality_lookback : int
        Lookback window for data-quality filter (default 100).
    exclude : list of str
        Tickers to always exclude (e.g. ETFs, SPY).
    """

    def __init__(
        self,
        n_stocks: int = 100,
        adv_lookback: int = 63,
        quality_lookback: int = 100,
        exclude: Optional[List[str]] = None,
    ) -> None:
        self.n_stocks = n_stocks
        self.adv_lookback = adv_lookback
        self.quality_lookback = quality_lookback
        self.exclude = set(exclude or [])
        self._current_universe: List[str] = []

    def update(
        self,
        date: pd.Timestamp,
        prices: pd.DataFrame,
        dollar_volume: pd.DataFrame,
    ) -> List[str]:
        """
        Update the universe for the given date.

        Parameters
        ----------
        date : pd.Timestamp
            Current date.
        prices : pd.DataFrame
            Adjusted close prices (dates x tickers).
        dollar_volume : pd.DataFrame
            Daily dollar volume (dates x tickers).

        Returns
        -------
        list of str
            Updated universe.
        """
        # Step 1: data-quality filter
        quality_pass = data_quality_filter(prices, date, lookback=self.quality_lookback)
        quality_pass = [t for t in quality_pass if t not in self.exclude]

        # Step 2: liquidity ranking
        hist_dv = dollar_volume.loc[:date].tail(self.adv_lookback)
        adv = hist_dv[quality_pass].mean()
        adv = adv.dropna()

        top_n = adv.nlargest(self.n_stocks).index.tolist()
        self._current_universe = top_n
        logger.debug("Universe updated on %s: %d stocks", date, len(top_n))
        return top_n

    @property
    def current(self) -> List[str]:
        """Return the current universe."""
        return self._current_universe.copy()


# ---------------------------------------------------------------------------
# Monthly rebalance schedule
# ---------------------------------------------------------------------------

def get_monthly_refit_dates(
    trading_dates: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> List[pd.Timestamp]:
    """
    Return the first trading day of each calendar month within [start, end].

    Parameters
    ----------
    trading_dates : pd.DatetimeIndex
        All available trading dates.
    start : pd.Timestamp
        Start of the evaluation period.
    end : pd.Timestamp
        End of the evaluation period.

    Returns
    -------
    list of pd.Timestamp
        Monthly refit dates.
    """
    dates_in_range = trading_dates[(trading_dates >= start) & (trading_dates <= end)]
    refit_dates: List[pd.Timestamp] = []
    prev_month = -1

    for d in dates_in_range:
        if d.month != prev_month:
            refit_dates.append(d)
            prev_month = d.month

    return refit_dates
