"""
GARCH(1,1) estimation and recursive conditional-variance update utilities.

Uses the `arch` library for model fitting (Context7 confirmed).
Provides fallback logic when fitting fails or parameters violate
positivity / stationarity constraints.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

# Using arch library for GARCH fitting — Context7 confirmed
from arch import arch_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class GARCHParams:
    """Fitted GARCH(1,1) parameters for a single stock."""

    mu: float = 0.0
    omega: float = 1e-6
    alpha: float = 0.05
    beta: float = 0.90
    last_sigma2: float = 1e-4   # last conditional variance from fit window
    last_epsilon2: float = 0.0  # last squared innovation from fit window
    valid: bool = True          # False if fit failed / fallback used


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_garch(
    returns: np.ndarray,
    fallback_vol: Optional[float] = None,
) -> GARCHParams:
    """
    Fit a GARCH(1,1) model with constant mean to a return series.

    Parameters
    ----------
    returns : np.ndarray
        1-D array of log returns (length >= 30 recommended).
    fallback_vol : float, optional
        Annualised volatility to use as fallback if fitting fails.
        If None, the sample standard deviation is used.

    Returns
    -------
    GARCHParams
        Fitted parameters and last conditional variance state.
    """
    if len(returns) < 30:
        return _fallback_params(returns, fallback_vol)

    # Scale returns to percent to improve numerical conditioning
    scale = 100.0
    r_scaled = returns * scale

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(r_scaled, mean="Constant", vol="GARCH", p=1, q=1, rescale=False)
            res = am.fit(disp="off", show_warning=False, options={"maxiter": 500})

        params = res.params
        mu_raw = float(params.get("mu", 0.0)) / scale
        omega_raw = float(params.get("omega", 1e-6)) / (scale ** 2)
        alpha_raw = float(params.get("alpha[1]", 0.05))
        beta_raw = float(params.get("beta[1]", 0.90))

        # Validate positivity and stationarity
        if (
            omega_raw <= 0
            or alpha_raw < 0
            or beta_raw < 0
            or alpha_raw + beta_raw >= 1.0
        ):
            logger.debug("GARCH params invalid, using fallback.")
            return _fallback_params(returns, fallback_vol)

        # Last conditional variance (unscaled)
        cond_var_scaled = res.conditional_volatility.iloc[-1] ** 2
        last_sigma2 = float(cond_var_scaled) / (scale ** 2)
        last_eps2 = float((r_scaled.iloc[-1] - params.get("mu", 0.0)) ** 2) / (scale ** 2)

        return GARCHParams(
            mu=mu_raw,
            omega=omega_raw,
            alpha=alpha_raw,
            beta=beta_raw,
            last_sigma2=last_sigma2,
            last_epsilon2=last_eps2,
            valid=True,
        )

    except Exception as exc:  # noqa: BLE001
        logger.debug("GARCH fit failed (%s), using fallback.", exc)
        return _fallback_params(returns, fallback_vol)


def _fallback_params(
    returns: np.ndarray,
    fallback_vol: Optional[float] = None,
) -> GARCHParams:
    """Return conservative GARCH parameters based on sample statistics."""
    mu = float(np.nanmean(returns)) if len(returns) > 0 else 0.0
    if fallback_vol is not None:
        daily_vol = fallback_vol / np.sqrt(252)
    else:
        daily_vol = float(np.nanstd(returns)) if len(returns) > 1 else 1e-3
        daily_vol = max(daily_vol, 1e-5)

    sigma2 = daily_vol ** 2
    # Use IGARCH-like fallback: omega small, alpha=0.05, beta=0.90
    omega = sigma2 * (1 - 0.05 - 0.90)
    omega = max(omega, 1e-10)
    last_eps2 = (returns[-1] - mu) ** 2 if len(returns) > 0 else sigma2

    return GARCHParams(
        mu=mu,
        omega=omega,
        alpha=0.05,
        beta=0.90,
        last_sigma2=sigma2,
        last_epsilon2=last_eps2,
        valid=False,
    )


# ---------------------------------------------------------------------------
# Recursive update
# ---------------------------------------------------------------------------

def update_sigma2(
    params: GARCHParams,
    prev_sigma2: float,
    prev_epsilon2: float,
) -> float:
    """
    Recursively update the GARCH(1,1) conditional variance.

    sigma^2_t = omega + alpha * epsilon^2_{t-1} + beta * sigma^2_{t-1}

    Parameters
    ----------
    params : GARCHParams
        Fitted GARCH parameters.
    prev_sigma2 : float
        Previous conditional variance.
    prev_epsilon2 : float
        Previous squared innovation (r_{t-1} - mu)^2.

    Returns
    -------
    float
        Updated conditional variance.
    """
    sigma2 = params.omega + params.alpha * prev_epsilon2 + params.beta * prev_sigma2
    return max(sigma2, 1e-12)


def batch_fit_garch(
    returns_df: pd.DataFrame,
    window: int = 200,
    fit_date: Optional[pd.Timestamp] = None,
) -> Dict[str, GARCHParams]:
    """
    Fit GARCH(1,1) for all columns in a returns DataFrame using the last
    `window` observations up to `fit_date`.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    window : int
        Number of trading days to use for fitting.
    fit_date : pd.Timestamp, optional
        Last date to include.  Defaults to the last index date.

    Returns
    -------
    dict
        Mapping ticker -> GARCHParams.
    """
    if fit_date is None:
        fit_date = returns_df.index[-1]

    hist = returns_df.loc[:fit_date].tail(window)
    result: Dict[str, GARCHParams] = {}

    for col in hist.columns:
        series = hist[col].dropna().values
        result[col] = fit_garch(series)

    return result


# ---------------------------------------------------------------------------
# State tracker
# ---------------------------------------------------------------------------

class GARCHStateTracker:
    """
    Maintains per-stock GARCH state (sigma^2, epsilon^2) and supports
    daily recursive updates between monthly refits.
    """

    def __init__(self) -> None:
        self._params: Dict[str, GARCHParams] = {}
        self._sigma2: Dict[str, float] = {}
        self._epsilon2: Dict[str, float] = {}

    def refit(
        self,
        returns_df: pd.DataFrame,
        fit_date: pd.Timestamp,
        window: int = 200,
    ) -> None:
        """
        Refit GARCH for all stocks in returns_df up to fit_date.

        Parameters
        ----------
        returns_df : pd.DataFrame
            Log-return DataFrame.
        fit_date : pd.Timestamp
            Last date to include in the fit window.
        window : int
            Number of trading days for fitting.
        """
        new_params = batch_fit_garch(returns_df, window=window, fit_date=fit_date)
        for ticker, p in new_params.items():
            self._params[ticker] = p
            self._sigma2[ticker] = p.last_sigma2
            self._epsilon2[ticker] = p.last_epsilon2

    def step(
        self,
        returns_row: pd.Series,
    ) -> Dict[str, float]:
        """
        Advance the GARCH state by one day using observed returns.

        Parameters
        ----------
        returns_row : pd.Series
            Observed log returns for date t (index = tickers).

        Returns
        -------
        dict
            Mapping ticker -> current conditional volatility (sigma_t).
        """
        sigma_t: Dict[str, float] = {}
        for ticker in returns_row.index:
            if ticker not in self._params:
                continue
            p = self._params[ticker]
            prev_s2 = self._sigma2.get(ticker, p.last_sigma2)
            prev_e2 = self._epsilon2.get(ticker, p.last_epsilon2)

            new_s2 = update_sigma2(p, prev_s2, prev_e2)
            r = returns_row.get(ticker, np.nan)
            if np.isfinite(r):
                new_e2 = (r - p.mu) ** 2
            else:
                new_e2 = prev_e2

            self._sigma2[ticker] = new_s2
            self._epsilon2[ticker] = new_e2
            sigma_t[ticker] = np.sqrt(new_s2)

        return sigma_t

    def get_sigma(self, ticker: str) -> float:
        """Return current conditional volatility for a ticker."""
        s2 = self._sigma2.get(ticker, 1e-4)
        return np.sqrt(max(s2, 1e-12))

    def get_params(self, ticker: str) -> Optional[GARCHParams]:
        """Return fitted parameters for a ticker."""
        return self._params.get(ticker)

    @property
    def tickers(self) -> list:
        return list(self._params.keys())
