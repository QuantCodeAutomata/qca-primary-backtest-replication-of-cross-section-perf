"""
Portfolio construction and factor-hedging module.

Implements four hedge configurations:
  H0 – no hedge (dollar-neutral only)
  H1 – hedge market exposure
  H2 – hedge volatility exposure
  H3 – hedge both market and volatility

Hedging is done by projecting the signal vector onto the orthogonal
complement of the exposure matrix B_t:
    w_t = alpha_t - B_t (B_t' B_t)^{-1} B_t' alpha_t

Weights are then normalised to unit gross exposure: sum |w_i| = 1.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Volatility factor construction
# ---------------------------------------------------------------------------

def compute_vol_factor_returns(
    returns: pd.DataFrame,
    vol_lookback: int = 21,
    n_long: int = 20,
    n_short: int = 20,
) -> pd.Series:
    """
    Construct a daily tradable volatility factor return series as a
    long-short spread between low- and high-volatility stocks.

    Stocks are sorted by trailing realized volatility (std of log returns
    over `vol_lookback` days).  The factor is long the lowest-vol quintile
    and short the highest-vol quintile, equal-weighted.

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    vol_lookback : int
        Lookback window for realized volatility estimation.
    n_long : int
        Number of low-vol stocks to go long.
    n_short : int
        Number of high-vol stocks to go short.

    Returns
    -------
    pd.Series
        Daily factor return series indexed by date.
    """
    # Vectorised: compute rolling std for all stocks at once
    rolling_vol = returns.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    factor_returns = pd.Series(np.nan, index=returns.index, dtype=np.float64)

    for i in range(vol_lookback, len(returns)):
        vols = rolling_vol.iloc[i].dropna()
        if len(vols) < n_long + n_short:
            continue
        sorted_vols = vols.sort_values()
        low_vol = sorted_vols.index[:n_long]
        high_vol = sorted_vols.index[-n_short:]
        r_today = returns.iloc[i]
        long_ret = r_today[low_vol].mean()
        short_ret = r_today[high_vol].mean()
        factor_returns.iloc[i] = long_ret - short_ret

    return factor_returns


# ---------------------------------------------------------------------------
# Factor exposure estimation
# ---------------------------------------------------------------------------

def estimate_factor_exposures(
    returns: pd.DataFrame,
    factor_returns: Dict[str, pd.Series],
    window: int = 252,
    date: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Estimate each stock's exposure to each factor via OLS regression over
    a rolling window.

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    factor_returns : dict
        Mapping factor_name -> daily factor return Series.
    window : int
        Rolling window length in trading days.
    date : pd.Timestamp, optional
        Last date to include.

    Returns
    -------
    pd.DataFrame
        Exposure matrix (tickers x factors).
    """
    if date is None:
        date = returns.index[-1]

    hist_stocks = returns.loc[:date].tail(window)

    # Build factor matrix
    factor_df = pd.DataFrame(factor_returns)
    factor_df = factor_df.loc[:date].tail(window)

    common_idx = hist_stocks.index.intersection(factor_df.index)
    hist_stocks = hist_stocks.loc[common_idx]
    factor_df = factor_df.loc[common_idx]

    exposures: Dict[str, Dict[str, float]] = {}
    F = factor_df.values  # (T, K)
    F_valid = np.all(np.isfinite(F), axis=1)

    for col in hist_stocks.columns:
        r = hist_stocks[col].values
        valid = F_valid & np.isfinite(r)
        if valid.sum() < 30:
            exposures[col] = {f: 0.0 for f in factor_returns}
            continue

        F_v = F[valid]
        r_v = r[valid]
        # OLS: beta = (F'F)^{-1} F'r
        try:
            betas, _, _, _ = np.linalg.lstsq(F_v, r_v, rcond=None)
            exposures[col] = {f: float(betas[k]) for k, f in enumerate(factor_returns)}
        except np.linalg.LinAlgError:
            exposures[col] = {f: 0.0 for f in factor_returns}

    return pd.DataFrame(exposures).T  # (tickers x factors)


# ---------------------------------------------------------------------------
# Signal residualisation / hedging
# ---------------------------------------------------------------------------

def hedge_signal(
    alpha: pd.Series,
    exposure_df: pd.DataFrame,
    hedge_factors: List[str],
) -> pd.Series:
    """
    Residualise the signal vector by projecting out factor exposures.

    w_t = alpha_t - B_t (B_t' B_t)^{-1} B_t' alpha_t

    where B_t includes a constant column (for dollar neutrality) and the
    selected factor exposure columns.

    Parameters
    ----------
    alpha : pd.Series
        Raw signal indexed by ticker.
    exposure_df : pd.DataFrame
        Factor exposure matrix (tickers x factors).
    hedge_factors : list of str
        Factor names to hedge.  Empty list → dollar-neutral only.

    Returns
    -------
    pd.Series
        Hedged (residualised) signal, dollar-neutral.
    """
    tickers = alpha.index.tolist()
    n = len(tickers)
    a = alpha.values.copy()

    # Build B matrix: constant + selected factor columns
    cols = ["const"] + hedge_factors
    B_list = [np.ones(n)]  # constant for dollar neutrality

    for f in hedge_factors:
        if f in exposure_df.columns:
            exp_vec = exposure_df.reindex(tickers)[f].fillna(0.0).values
        else:
            exp_vec = np.zeros(n)
        B_list.append(exp_vec)

    B = np.column_stack(B_list)  # (n, k)

    # Project: w = a - B (B'B)^{-1} B' a
    try:
        BtB = B.T @ B
        BtB_inv = np.linalg.pinv(BtB)
        proj = B @ BtB_inv @ B.T @ a
        w = a - proj
    except np.linalg.LinAlgError:
        # Fallback: simple demeaning
        w = a - np.mean(a)

    return pd.Series(w, index=tickers)


def normalise_weights(weights: pd.Series) -> pd.Series:
    """
    Normalise portfolio weights to unit gross exposure: sum |w_i| = 1.

    Parameters
    ----------
    weights : pd.Series
        Raw portfolio weights.

    Returns
    -------
    pd.Series
        Normalised weights.
    """
    gross = weights.abs().sum()
    if gross < 1e-12:
        return pd.Series(np.zeros(len(weights)), index=weights.index)
    return weights / gross


# ---------------------------------------------------------------------------
# Portfolio builder
# ---------------------------------------------------------------------------

HEDGE_CONFIGS: Dict[str, List[str]] = {
    "H0": [],
    "H1": ["market"],
    "H2": ["volatility"],
    "H3": ["market", "volatility"],
}


class PortfolioBuilder:
    """
    Constructs hedged, normalised portfolio weights for all 12 strategy
    variants (3 signals × 4 hedge configurations).

    Factor exposures are cached and only recomputed on monthly refit dates
    (when `force_refit=True` is passed to build_weights).

    Parameters
    ----------
    vol_lookback : int
        Lookback for volatility factor construction.
    exposure_window : int
        Rolling window for factor-exposure estimation.
    """

    def __init__(
        self,
        vol_lookback: int = 21,
        exposure_window: int = 252,
    ) -> None:
        self.vol_lookback = vol_lookback
        self.exposure_window = exposure_window
        self._exposure_df: Optional[pd.DataFrame] = None
        self._last_tickers: Optional[List[str]] = None

    def build_weights(
        self,
        date: pd.Timestamp,
        signals: Dict[str, pd.Series],
        returns_hist: pd.DataFrame,
        market_returns_hist: pd.Series,
        vol_factor_hist: pd.Series,
        force_refit: bool = False,
    ) -> Dict[str, pd.Series]:
        """
        Build normalised weights for all 12 variants.

        Parameters
        ----------
        date : pd.Timestamp
            Current date.
        signals : dict
            Keys 'S1', 'S2', 'S3' → raw alpha signals.
        returns_hist : pd.DataFrame
            Historical log returns up to date t.
        market_returns_hist : pd.Series
            Historical SPY log returns up to date t.
        vol_factor_hist : pd.Series
            Historical volatility factor returns up to date t.
        force_refit : bool
            If True, recompute factor exposures (monthly refit).

        Returns
        -------
        dict
            Keys like 'S1_H0', 'S1_H1', ... → normalised weight Series.
        """
        # Get union of all signal tickers
        all_tickers: List[str] = []
        for s in signals.values():
            for t in s.index:
                if t not in all_tickers:
                    all_tickers.append(t)

        if not all_tickers:
            return {}

        tickers_changed = (self._last_tickers != all_tickers)

        # Estimate factor exposures only on refit dates or ticker change
        if force_refit or tickers_changed or self._exposure_df is None:
            factor_returns_dict = {
                "market": market_returns_hist,
                "volatility": vol_factor_hist,
            }
            self._exposure_df = estimate_factor_exposures(
                returns_hist[all_tickers],
                factor_returns_dict,
                window=self.exposure_window,
                date=date,
            )
            self._last_tickers = all_tickers

        weights: Dict[str, pd.Series] = {}
        for sig_name, alpha in signals.items():
            if alpha.empty:
                for h_name in HEDGE_CONFIGS:
                    weights[f"{sig_name}_{h_name}"] = pd.Series(dtype=float)
                continue

            for h_name, hedge_factors in HEDGE_CONFIGS.items():
                hedged = hedge_signal(alpha, self._exposure_df, hedge_factors)
                normed = normalise_weights(hedged)
                weights[f"{sig_name}_{h_name}"] = normed

        return weights
