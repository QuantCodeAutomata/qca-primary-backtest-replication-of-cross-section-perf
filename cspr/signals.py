"""
CSPR signal construction.

Implements three signal variants:
  S1 – raw-return cross-sectional dependence (baseline)
  S2 – market-net (SPY-residual) cross-sectional dependence
  S3 – market-net ranked signal (cross-sectional percentile ranks)

The core formula (paper notation):
    mu_bar_{i,t} = mu_i + sigma_{t,i} * R_{i,J} * R^{-1}_{J,J}
                   * ((r_{t,J} - mu_J) / sigma_{t,J})
    alpha_{i,t}  = 2 * mu_bar_{i,t} - r_{t,i}
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cspr.garch_utils import GARCHParams, GARCHStateTracker
from cspr.matrix_utils import (
    build_correlation_matrix,
    regularised_pseudo_inverse,
    woodbury_conditional_multipliers,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Market-beta estimation
# ---------------------------------------------------------------------------

def estimate_market_betas(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    window: int = 252,
    date: Optional[pd.Timestamp] = None,
) -> pd.Series:
    """
    Estimate each stock's OLS beta against the market (SPY) using a
    rolling window of `window` trading days ending at `date`.

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    market_returns : pd.Series
        Market (SPY) log returns.
    window : int
        Rolling window length in trading days.
    date : pd.Timestamp, optional
        Last date to include.  Defaults to last index date.

    Returns
    -------
    pd.Series
        Beta estimates indexed by ticker.
    """
    if date is None:
        date = returns.index[-1]

    hist_stocks = returns.loc[:date].tail(window)
    hist_mkt = market_returns.loc[:date].tail(window)

    # Align
    common_idx = hist_stocks.index.intersection(hist_mkt.index)
    hist_stocks = hist_stocks.loc[common_idx]
    hist_mkt = hist_mkt.loc[common_idx]

    mkt_vals = hist_mkt.values
    mkt_var = np.nanvar(mkt_vals, ddof=1)
    if mkt_var < 1e-12:
        return pd.Series(np.zeros(len(returns.columns)), index=returns.columns)

    betas: Dict[str, float] = {}
    for col in hist_stocks.columns:
        stock_vals = hist_stocks[col].values
        valid = np.isfinite(stock_vals) & np.isfinite(mkt_vals)
        if valid.sum() < 30:
            betas[col] = 1.0
            continue
        cov = np.cov(stock_vals[valid], mkt_vals[valid])[0, 1]
        betas[col] = cov / mkt_var

    return pd.Series(betas)


def compute_market_net_returns(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    betas: pd.Series,
) -> pd.DataFrame:
    """
    Compute market-net residual returns: epsilon_i(t) = r_i(t) - beta_i * R_M(t).

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    market_returns : pd.Series
        Market (SPY) log returns.
    betas : pd.Series
        Beta estimates indexed by ticker.

    Returns
    -------
    pd.DataFrame
        Residual return DataFrame (same shape as returns).
    """
    common_dates = returns.index.intersection(market_returns.index)
    r = returns.loc[common_dates]
    m = market_returns.loc[common_dates]

    residuals = r.copy()
    for col in r.columns:
        beta = betas.get(col, 1.0)
        residuals[col] = r[col] - beta * m

    return residuals


# ---------------------------------------------------------------------------
# Dependence matrix construction
# ---------------------------------------------------------------------------

def build_dependence_matrix(
    series: pd.DataFrame,
    window: int = 200,
    date: Optional[pd.Timestamp] = None,
    target_condition: float = 1e3,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Build the cross-sectional dependence (correlation) matrix R and its
    regularised pseudo-inverse from a return or residual series.

    Parameters
    ----------
    series : pd.DataFrame
        Return or residual DataFrame (dates x tickers).
    window : int
        Trailing window length.
    date : pd.Timestamp, optional
        Last date to include.
    target_condition : float
        Target condition number for pseudo-inverse regularisation.

    Returns
    -------
    tuple
        (R, R_pinv, tickers) where R and R_pinv are (N x N) arrays and
        tickers is the ordered list of column names.
    """
    if date is None:
        date = series.index[-1]

    hist = series.loc[:date].tail(window)
    # Drop columns with too many NaNs (>20% missing)
    valid_cols = hist.columns[hist.isna().mean() < 0.2].tolist()
    hist = hist[valid_cols]

    arr = hist.values.astype(np.float64)
    R = build_correlation_matrix(arr, ensure_psd=True)
    R_pinv, _ = regularised_pseudo_inverse(R, target_condition=target_condition)

    return R, R_pinv, valid_cols


# ---------------------------------------------------------------------------
# CSPR signal computation
# ---------------------------------------------------------------------------

def compute_cspr_signal(
    r_t: np.ndarray,
    mu: np.ndarray,
    sigma_t: np.ndarray,
    R: np.ndarray,
    R_pinv: np.ndarray,
) -> np.ndarray:
    """
    Compute the CSPR alpha signal for all stocks on date t.

    Formula (paper notation):
        mu_bar_{i,t} = mu_i + sigma_{t,i} * R_{i,J} * R^{-1}_{J,J}
                       * ((r_{t,J} - mu_J) / sigma_{t,J})
        alpha_{i,t}  = 2 * mu_bar_{i,t} - r_{t,i}

    Vectorised implementation using the Schur-complement identity:
        R_{JJ}^{-1} = A_{JJ} - A_{Ji} A_{iJ} / A_{ii}   (A = R_pinv)

    This yields a closed-form vectorised expression for all i simultaneously:
        cond_contrib_i = (R @ v)_i - v_i * (1 + c_i / A_{ii})
    where v = A @ z, c_i = (R @ A)_{ii} - A_{ii}.

    Parameters
    ----------
    r_t : np.ndarray
        Observed returns at time t, shape (N,).
    mu : np.ndarray
        GARCH mean parameters, shape (N,).
    sigma_t : np.ndarray
        Current conditional volatilities, shape (N,).
    R : np.ndarray
        (N x N) correlation matrix.
    R_pinv : np.ndarray
        (N x N) regularised pseudo-inverse of R.

    Returns
    -------
    np.ndarray
        Alpha signal, shape (N,).
    """
    # Standardised innovations: z_i = (r_i - mu_i) / sigma_i
    sigma_safe = np.where(sigma_t > 1e-10, sigma_t, 1e-10)
    z = (r_t - mu) / sigma_safe

    # Vectorised Schur-complement conditional mean
    # v = A @ z  (n,)
    v = R_pinv @ z
    # Rv = R @ v  (n,)
    Rv = R @ v
    # w_diag = diag(R @ A)  (n,)
    w_diag = np.einsum("ij,ji->i", R, R_pinv)
    # A_diag = diag(A)  (n,)
    A_diag = np.diag(R_pinv)
    # c_i = (R @ A)_{ii} - A_{ii}
    c = w_diag - A_diag
    # Safe division
    A_diag_safe = np.where(np.abs(A_diag) > 1e-12, A_diag, 1e-12)
    # cond_contrib_i = Rv_i - v_i * (1 + c_i / A_{ii})
    cond_contrib = Rv - v * (1.0 + c / A_diag_safe)

    mu_bar = mu + sigma_safe * cond_contrib
    alpha = 2.0 * mu_bar - r_t

    return alpha


# ---------------------------------------------------------------------------
# Signal variants
# ---------------------------------------------------------------------------

class CSPRSignalBuilder:
    """
    Builds CSPR signal variants S1, S2, S3 for a given universe on each day.

    Correlation matrices and market betas are cached and only recomputed on
    monthly refit dates (when `force_refit=True` is passed to compute_signals).

    Parameters
    ----------
    garch_tracker : GARCHStateTracker
        Maintains per-stock GARCH state.
    corr_window : int
        Trailing window for correlation matrix estimation.
    beta_window : int
        Trailing window for market-beta estimation.
    target_condition : float
        Target condition number for matrix regularisation.
    """

    def __init__(
        self,
        garch_tracker: GARCHStateTracker,
        corr_window: int = 200,
        beta_window: int = 252,
        target_condition: float = 1e3,
    ) -> None:
        self.garch_tracker = garch_tracker
        self.corr_window = corr_window
        self.beta_window = beta_window
        self.target_condition = target_condition

        # Cached state (refreshed on refit dates)
        self._R1: Optional[np.ndarray] = None
        self._R1_pinv: Optional[np.ndarray] = None
        self._cols1: Optional[List[str]] = None
        self._R2: Optional[np.ndarray] = None
        self._R2_pinv: Optional[np.ndarray] = None
        self._cols2: Optional[List[str]] = None
        self._betas: Optional[pd.Series] = None
        self._last_universe: Optional[List[str]] = None

    def compute_signals(
        self,
        date: pd.Timestamp,
        universe: List[str],
        returns_hist: pd.DataFrame,
        market_returns_hist: pd.Series,
        r_t: pd.Series,
        r_mkt_t: float,
        force_refit: bool = False,
    ) -> Dict[str, pd.Series]:
        """
        Compute S1, S2, S3 signals for the given universe on date t.

        Parameters
        ----------
        date : pd.Timestamp
            Current date.
        universe : list of str
            Active stock universe.
        returns_hist : pd.DataFrame
            Historical log returns up to and including date t.
        market_returns_hist : pd.Series
            Historical SPY log returns up to and including date t.
        r_t : pd.Series
            Observed log returns on date t (index = tickers).
        r_mkt_t : float
            Observed SPY log return on date t.
        force_refit : bool
            If True, recompute correlation matrices and betas (monthly refit).

        Returns
        -------
        dict
            Keys 'S1', 'S2', 'S3' mapping to pd.Series of alpha signals
            indexed by ticker.
        """
        # Filter universe to stocks with GARCH params
        active = [t for t in universe if t in self.garch_tracker.tickers]
        if len(active) < 5:
            empty = pd.Series(dtype=float)
            return {"S1": empty, "S2": empty, "S3": empty}

        universe_changed = (self._last_universe != active)

        # Recompute correlation matrices on refit dates or universe change
        if force_refit or universe_changed or self._R1 is None:
            self._R1, self._R1_pinv, self._cols1 = build_dependence_matrix(
                returns_hist[active],
                window=self.corr_window,
                date=date,
                target_condition=self.target_condition,
            )
            self._betas = estimate_market_betas(
                returns_hist[active],
                market_returns_hist,
                window=self.beta_window,
                date=date,
            )
            resid_hist = compute_market_net_returns(
                returns_hist[active], market_returns_hist, self._betas
            )
            self._R2, self._R2_pinv, self._cols2 = build_dependence_matrix(
                resid_hist,
                window=self.corr_window,
                date=date,
                target_condition=self.target_condition,
            )
            self._last_universe = active

        # Gather GARCH state
        mu_arr = np.array([self.garch_tracker.get_params(t).mu for t in active])
        sigma_arr = np.array([self.garch_tracker.get_sigma(t) for t in active])
        r_arr = r_t.reindex(active).fillna(0.0).values

        # ---- S1: raw-return dependence ----
        idx1 = [active.index(c) for c in self._cols1]
        alpha_s1 = compute_cspr_signal(
            r_arr[idx1], mu_arr[idx1], sigma_arr[idx1], self._R1, self._R1_pinv
        )
        s1 = pd.Series(alpha_s1, index=self._cols1)

        # ---- S2: market-net dependence ----
        idx2 = [active.index(c) for c in self._cols2]
        # Market-net observed return for signal computation
        r_net_arr = r_arr - self._betas.reindex(active).fillna(1.0).values * r_mkt_t
        alpha_s2 = compute_cspr_signal(
            r_net_arr[idx2], mu_arr[idx2], sigma_arr[idx2], self._R2, self._R2_pinv
        )
        s2 = pd.Series(alpha_s2, index=self._cols2)

        # ---- S3: ranked market-net signal ----
        s3 = _rank_signal(s2)

        return {"S1": s1, "S2": s2, "S3": s3}


def _rank_signal(signal: pd.Series) -> pd.Series:
    """
    Replace signal values with cross-sectional centered percentile ranks
    in [-0.5, 0.5].

    Parameters
    ----------
    signal : pd.Series
        Raw alpha signal.

    Returns
    -------
    pd.Series
        Ranked signal in [-0.5, 0.5].
    """
    if signal.empty:
        return signal.copy()
    n = len(signal)
    ranks = signal.rank(method="average")
    # Centered percentile: (rank - 0.5) / n - 0.5  → range ≈ [-0.5, 0.5]
    centered = (ranks - 0.5) / n - 0.5
    return centered
