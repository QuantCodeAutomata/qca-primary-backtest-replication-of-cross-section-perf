"""
Matrix diagnostics module (Experiment 2).

Tests the paper's claim that raw stock-return correlation matrices are
dominated by market exposure and poorly conditioned, while market-net
residual correlation matrices exhibit much lower average correlation and
better condition numbers.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from cspr.matrix_utils import (
    build_correlation_matrix,
    matrix_diagnostics,
    nearest_psd,
    regularised_pseudo_inverse,
)
from cspr.signals import estimate_market_betas, compute_market_net_returns

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core diagnostic functions
# ---------------------------------------------------------------------------

def compute_raw_and_residual_matrices(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    date: pd.Timestamp,
    window: int = 200,
    beta_window: int = 252,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Compute raw-return and market-net residual correlation matrices.

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame (dates x tickers).
    market_returns : pd.Series
        SPY log returns.
    date : pd.Timestamp
        Reference date.
    window : int
        Trailing window for correlation estimation.
    beta_window : int
        Trailing window for beta estimation.

    Returns
    -------
    tuple
        (R_raw, R_residual, tickers)
    """
    hist = returns.loc[:date].tail(window)
    valid_cols = hist.columns[hist.isna().mean() < 0.2].tolist()
    hist = hist[valid_cols]

    # Raw correlation matrix
    R_raw = build_correlation_matrix(hist.values, ensure_psd=True)

    # Market-net residuals
    betas = estimate_market_betas(returns[valid_cols], market_returns,
                                  window=beta_window, date=date)
    resid = compute_market_net_returns(hist, market_returns.loc[:date].tail(window), betas)
    R_resid = build_correlation_matrix(resid.values, ensure_psd=True)

    return R_raw, R_resid, valid_cols


def run_matrix_diagnostics(
    returns: pd.DataFrame,
    market_returns: pd.Series,
    dates: List[pd.Timestamp],
    window: int = 200,
    beta_window: int = 252,
    target_condition: float = 1e3,
) -> pd.DataFrame:
    """
    Run matrix diagnostics over multiple dates and return a summary DataFrame.

    Parameters
    ----------
    returns : pd.DataFrame
        Log-return DataFrame.
    market_returns : pd.Series
        SPY log returns.
    dates : list of pd.Timestamp
        Dates to evaluate.
    window : int
        Correlation estimation window.
    beta_window : int
        Beta estimation window.
    target_condition : float
        Target condition number for regularisation.

    Returns
    -------
    pd.DataFrame
        Diagnostic statistics per date.
    """
    records = []

    for date in dates:
        try:
            R_raw, R_resid, tickers = compute_raw_and_residual_matrices(
                returns, market_returns, date, window, beta_window
            )

            diag_raw = matrix_diagnostics(R_raw)
            diag_resid = matrix_diagnostics(R_resid)

            # Regularised pseudo-inverses
            _, n_drop_raw = regularised_pseudo_inverse(R_raw, target_condition)
            _, n_drop_resid = regularised_pseudo_inverse(R_resid, target_condition)

            # Condition number after regularisation
            R_raw_reg = _regularised_matrix(R_raw, target_condition)
            R_resid_reg = _regularised_matrix(R_resid, target_condition)
            cond_raw_reg = matrix_diagnostics(R_raw_reg)["condition_number"]
            cond_resid_reg = matrix_diagnostics(R_resid_reg)["condition_number"]

            records.append({
                "date": date,
                "n_stocks": len(tickers),
                "raw_avg_corr": diag_raw["avg_off_diag_corr"],
                "raw_cond": diag_raw["condition_number"],
                "raw_cond_reg": cond_raw_reg,
                "raw_n_dropped": n_drop_raw,
                "resid_avg_corr": diag_resid["avg_off_diag_corr"],
                "resid_cond": diag_resid["condition_number"],
                "resid_cond_reg": cond_resid_reg,
                "resid_n_dropped": n_drop_resid,
            })

        except Exception as exc:  # noqa: BLE001
            logger.warning("Diagnostics failed on %s: %s", date, exc)

    return pd.DataFrame(records)


def _regularised_matrix(corr: np.ndarray, target_condition: float) -> np.ndarray:
    """Return a regularised version of the correlation matrix."""
    from scipy.linalg import eigh
    vals, vecs = eigh(corr)
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    max_val = vals[0]
    threshold = max_val / target_condition
    vals_reg = np.maximum(vals, threshold)
    reg = vecs @ np.diag(vals_reg) @ vecs.T
    reg = (reg + reg.T) / 2.0
    np.fill_diagonal(reg, 1.0)
    return reg


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_correlation_heatmaps(
    R_raw: np.ndarray,
    R_resid: np.ndarray,
    tickers: List[str],
    save_path: Optional[str] = None,
    title_suffix: str = "",
) -> plt.Figure:
    """
    Generate side-by-side heatmaps of raw and residual correlation matrices.

    Parameters
    ----------
    R_raw : np.ndarray
        Raw-return correlation matrix.
    R_resid : np.ndarray
        Market-net residual correlation matrix.
    tickers : list of str
        Ticker labels.
    save_path : str, optional
        File path to save the figure.
    title_suffix : str
        Appended to plot titles.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    # Limit labels for readability
    n = len(tickers)
    label_step = max(1, n // 20)
    labels = [t if i % label_step == 0 else "" for i, t in enumerate(tickers)]

    for ax, mat, title in zip(
        axes,
        [R_raw, R_resid],
        [f"Raw-Return Correlation Matrix{title_suffix}",
         f"Market-Net Residual Correlation Matrix{title_suffix}"],
    ):
        sns.heatmap(
            mat,
            ax=ax,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=13)
        ax.tick_params(axis="both", labelsize=6)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved heatmap to %s", save_path)

    return fig


def plot_eigenvalue_spectra(
    R_raw: np.ndarray,
    R_resid: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot eigenvalue spectra of raw and residual correlation matrices.

    Parameters
    ----------
    R_raw : np.ndarray
        Raw-return correlation matrix.
    R_resid : np.ndarray
        Market-net residual correlation matrix.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    from scipy.linalg import eigh

    vals_raw = np.sort(eigh(R_raw, eigvals_only=True))[::-1]
    vals_resid = np.sort(eigh(R_resid, eigvals_only=True))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, vals, title, color in zip(
        axes,
        [vals_raw, vals_resid],
        ["Raw-Return Eigenvalue Spectrum", "Market-Net Residual Eigenvalue Spectrum"],
        ["steelblue", "darkorange"],
    ):
        ax.bar(range(len(vals)), vals, color=color, alpha=0.7)
        ax.set_xlabel("Eigenvalue Index (sorted descending)")
        ax.set_ylabel("Eigenvalue")
        ax.set_title(title)
        ax.set_yscale("log")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved eigenvalue spectrum to %s", save_path)

    return fig
