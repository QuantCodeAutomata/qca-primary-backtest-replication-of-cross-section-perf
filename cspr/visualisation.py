"""
Visualisation utilities for CSPR backtest results.

Uses matplotlib and seaborn for all plots.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cumulative return plots
# ---------------------------------------------------------------------------

def plot_cumulative_returns(
    returns_dict: Dict[str, pd.Series],
    title: str = "Cumulative Returns",
    save_path: Optional[str] = None,
    figsize: tuple = (16, 8),
) -> plt.Figure:
    """
    Plot cumulative return curves for multiple strategy variants.

    Parameters
    ----------
    returns_dict : dict
        Mapping variant_name -> daily return Series.
    title : str
        Plot title.
    save_path : str, optional
        File path to save the figure.
    figsize : tuple
        Figure size.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.tab20(np.linspace(0, 1, len(returns_dict)))

    for (name, rets), color in zip(returns_dict.items(), colors):
        if rets.empty:
            continue
        cum = (1 + rets.dropna()).cumprod()
        ax.plot(cum.index, cum.values, label=name, color=color, linewidth=1.2)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (1 = start)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved cumulative returns plot to %s", save_path)

    return fig


def plot_sharpe_comparison(
    metrics_df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Bar chart comparing Sharpe ratios across strategy variants.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        DataFrame with 'variant' and 'sharpe_ratio' columns.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    df = metrics_df.sort_values("sharpe_ratio", ascending=True)
    colors = ["tomato" if v < 0 else "steelblue" for v in df["sharpe_ratio"]]

    ax.barh(df["variant"], df["sharpe_ratio"], color=colors, alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Annualised Sharpe Ratio")
    ax.set_title("Sharpe Ratio Comparison – All 12 Strategy Variants")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved Sharpe comparison plot to %s", save_path)

    return fig


def plot_return_histograms(
    returns_dict: Dict[str, pd.Series],
    variants: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot histograms of daily returns for selected strategy variants.

    Parameters
    ----------
    returns_dict : dict
        Mapping variant_name -> daily return Series.
    variants : list of str, optional
        Subset of variants to plot.  Defaults to all.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    if variants is None:
        variants = list(returns_dict.keys())

    n = len(variants)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
    axes = np.array(axes).flatten()

    for i, variant in enumerate(variants):
        ax = axes[i]
        rets = returns_dict.get(variant, pd.Series(dtype=float)).dropna()
        if not rets.empty:
            ax.hist(rets * 100, bins=50, color="steelblue", alpha=0.7, edgecolor="white")
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(variant, fontsize=10)
            ax.set_xlabel("Daily Return (%)")
            ax.set_ylabel("Frequency")

    # Hide unused axes
    for j in range(len(variants), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Daily Return Distributions", fontsize=13, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved return histograms to %s", save_path)

    return fig


def plot_grouped_cumulative(
    returns_dict: Dict[str, pd.Series],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot cumulative returns grouped by signal type (S1, S2, S3) in subplots.

    Parameters
    ----------
    returns_dict : dict
        Mapping variant_name -> daily return Series.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
    signals = ["S1", "S2", "S3"]
    hedges = ["H0", "H1", "H2", "H3"]
    colors = {"H0": "gray", "H1": "steelblue", "H2": "darkorange", "H3": "green"}

    for ax, sig in zip(axes, signals):
        for h in hedges:
            key = f"{sig}_{h}"
            rets = returns_dict.get(key, pd.Series(dtype=float)).dropna()
            if not rets.empty:
                cum = (1 + rets).cumprod()
                ax.plot(cum.index, cum.values, label=h, color=colors[h], linewidth=1.5)

        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_title(f"Signal {sig}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.legend(title="Hedge", fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Cumulative Returns by Signal and Hedge Configuration", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved grouped cumulative plot to %s", save_path)

    return fig
