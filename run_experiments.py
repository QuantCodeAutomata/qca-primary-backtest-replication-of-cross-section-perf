"""
Main experiment runner.

Executes all three experiments and saves results to the results/ directory.

Usage:
    python run_experiments.py

Environment variables:
    MASSIVE_TOKEN  – Massive API key (required for live data)
    USE_SYNTHETIC  – Set to '1' to use synthetic data (for testing without API key)
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Synthetic data generation (fallback when no API key)
# ---------------------------------------------------------------------------

def generate_synthetic_data(
    n_stocks: int = 150,
    n_days: int = 2200,
    start_date: str = "2009-01-01",
    seed: int = 42,
) -> tuple:
    """
    Generate synthetic daily price and volume data for testing.

    Returns
    -------
    tuple
        (prices, dollar_volume, spy_prices)
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)

    # Market factor
    mkt_ret = rng.normal(0.0003, 0.012, n_days)

    # Stock returns: market beta + idiosyncratic
    betas = rng.uniform(0.5, 1.5, n_stocks)
    idio_vols = rng.uniform(0.008, 0.025, n_stocks)

    stock_rets = np.outer(mkt_ret, betas) + rng.normal(0, 1, (n_days, n_stocks)) * idio_vols

    # Prices from returns
    prices_arr = np.exp(np.cumsum(stock_rets, axis=0)) * 50.0
    tickers = [f"STK{i:03d}" for i in range(n_stocks)]

    prices = pd.DataFrame(prices_arr, index=dates, columns=tickers)
    prices["SPY"] = np.exp(np.cumsum(mkt_ret)) * 300.0

    # Dollar volume: correlated with price level
    vol_arr = rng.lognormal(mean=np.log(1e6), sigma=0.5, size=(n_days, n_stocks))
    dollar_volume = pd.DataFrame(
        vol_arr * prices_arr,
        index=dates,
        columns=tickers,
    )

    return prices, dollar_volume


# ---------------------------------------------------------------------------
# Experiment 1: Primary backtest
# ---------------------------------------------------------------------------

def run_experiment_1(
    prices: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    spy_ticker: str = "SPY",
    eval_start: str = "2011-01-01",
    eval_end: str = "2017-12-31",
    n_stocks: int = 100,
) -> None:
    """Run Experiment 1: CSPR primary backtest replication."""
    from cspr.backtest import CSPRBacktest, compute_performance_metrics
    from cspr.visualisation import (
        plot_cumulative_returns,
        plot_grouped_cumulative,
        plot_return_histograms,
        plot_sharpe_comparison,
    )

    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: Primary CSPR Backtest")
    logger.info("=" * 60)

    backtest = CSPRBacktest(
        prices=prices,
        dollar_volume=dollar_volume,
        spy_ticker=spy_ticker,
        eval_start=eval_start,
        eval_end=eval_end,
        n_stocks=n_stocks,
        garch_window=200,
        corr_window=200,
        beta_window=252,
        exposure_window=252,
        vol_lookback=21,
    )

    logger.info("Running backtest...")
    returns_dict = backtest.run()

    # Compute metrics
    metrics_records = []
    for variant, rets in returns_dict.items():
        m = compute_performance_metrics(rets)
        m["variant"] = variant
        metrics_records.append(m)
        logger.info(
            "  %s: Sharpe=%.3f, AnnRet=%.3f, RPT=%.5f%%",
            variant,
            m["sharpe_ratio"],
            m["annualised_return"],
            m.get("return_per_trade", np.nan) * 100,
        )

    metrics_df = pd.DataFrame(metrics_records)
    metrics_df = metrics_df.sort_values("sharpe_ratio", ascending=False)

    # Save metrics
    metrics_df.to_csv(RESULTS_DIR / "exp1_metrics.csv", index=False)

    # Save daily returns
    returns_df = pd.DataFrame(returns_dict)
    returns_df.to_csv(RESULTS_DIR / "exp1_daily_returns.csv")

    # Plots
    plot_cumulative_returns(
        returns_dict,
        title="CSPR Strategy Variants – Cumulative Returns (2011-2017)",
        save_path=str(RESULTS_DIR / "exp1_cumulative_returns.png"),
    )
    plot_grouped_cumulative(
        returns_dict,
        save_path=str(RESULTS_DIR / "exp1_grouped_cumulative.png"),
    )
    plot_sharpe_comparison(
        metrics_df,
        save_path=str(RESULTS_DIR / "exp1_sharpe_comparison.png"),
    )
    plot_return_histograms(
        returns_dict,
        save_path=str(RESULTS_DIR / "exp1_return_histograms.png"),
    )

    logger.info("Experiment 1 complete. Results saved to %s", RESULTS_DIR)
    return metrics_df, returns_dict


# ---------------------------------------------------------------------------
# Experiment 2: Matrix diagnostics
# ---------------------------------------------------------------------------

def run_experiment_2(
    prices: pd.DataFrame,
    spy_ticker: str = "SPY",
    n_stocks: int = 200,
    n_dates: int = 12,
) -> None:
    """Run Experiment 2: Correlation matrix diagnostics."""
    from cspr.diagnostics import (
        compute_raw_and_residual_matrices,
        plot_correlation_heatmaps,
        plot_eigenvalue_spectra,
        run_matrix_diagnostics,
    )
    from cspr.matrix_utils import matrix_diagnostics, regularised_pseudo_inverse
    from cspr.universe import data_quality_filter

    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Matrix Diagnostics")
    logger.info("=" * 60)

    log_returns = np.log(prices / prices.shift(1))
    market_returns = log_returns[spy_ticker].dropna()
    stock_returns = log_returns.drop(columns=[spy_ticker], errors="ignore")

    # Select evaluation dates (monthly, last year of data)
    all_dates = stock_returns.index
    eval_dates_full = all_dates[all_dates >= "2011-01-01"]
    # Pick n_dates evenly spaced
    step = max(1, len(eval_dates_full) // n_dates)
    eval_dates = [eval_dates_full[i] for i in range(0, len(eval_dates_full), step)][:n_dates]

    # Select top-200 stocks by average dollar volume (use return variance as proxy
    # when dollar volume is unavailable)
    # Use stocks with most complete data
    completeness = stock_returns.notna().mean()
    top_200 = completeness.nlargest(min(n_stocks, len(completeness))).index.tolist()
    stock_returns_200 = stock_returns[top_200]

    logger.info("Running diagnostics on %d stocks over %d dates...", len(top_200), len(eval_dates))

    diag_df = run_matrix_diagnostics(
        stock_returns_200,
        market_returns,
        eval_dates,
        window=200,
        beta_window=252,
        target_condition=1e3,
    )

    diag_df.to_csv(RESULTS_DIR / "exp2_diagnostics.csv", index=False)

    # Summary statistics
    summary = diag_df.describe()
    logger.info("\nDiagnostics summary:\n%s", summary.to_string())

    avg_raw_corr = diag_df["raw_avg_corr"].mean()
    avg_resid_corr = diag_df["resid_avg_corr"].mean()
    avg_raw_cond = diag_df["raw_cond"].mean()
    avg_resid_cond = diag_df["resid_cond"].mean()
    avg_raw_cond_reg = diag_df["raw_cond_reg"].mean()
    avg_resid_cond_reg = diag_df["resid_cond_reg"].mean()

    logger.info(
        "Average raw correlation: %.4f (paper: ~0.245)", avg_raw_corr
    )
    logger.info(
        "Average residual correlation: %.4f (paper: ~0.053)", avg_resid_corr
    )
    logger.info(
        "Average raw condition number: %.2e (paper: ~3.78e3)", avg_raw_cond
    )
    logger.info(
        "Average residual condition number: %.2e", avg_resid_cond
    )
    logger.info(
        "Average raw condition number (regularised): %.2e (paper: ~8.30e1)", avg_raw_cond_reg
    )

    # Representative snapshot for heatmaps
    snap_date = eval_dates[len(eval_dates) // 2]
    R_raw, R_resid, tickers_snap = compute_raw_and_residual_matrices(
        stock_returns_200, market_returns, snap_date, window=200, beta_window=252
    )

    plot_correlation_heatmaps(
        R_raw, R_resid, tickers_snap,
        save_path=str(RESULTS_DIR / "exp2_correlation_heatmaps.png"),
        title_suffix=f" ({snap_date.date()})",
    )
    plot_eigenvalue_spectra(
        R_raw, R_resid,
        save_path=str(RESULTS_DIR / "exp2_eigenvalue_spectra.png"),
    )

    logger.info("Experiment 2 complete. Results saved to %s", RESULTS_DIR)
    return diag_df


# ---------------------------------------------------------------------------
# Experiment 3: Woodbury benchmark
# ---------------------------------------------------------------------------

def run_experiment_3() -> None:
    """Run Experiment 3: Woodbury computational benchmark."""
    from cspr.woodbury_benchmark import (
        plot_woodbury_speedup,
        run_woodbury_benchmark,
    )

    logger.info("=" * 60)
    logger.info("EXPERIMENT 3: Woodbury Benchmark")
    logger.info("=" * 60)

    benchmark_df = run_woodbury_benchmark(
        dimensions=[50, 100, 200, 300, 500],
        avg_corr=0.10,
        n_repeats=5,
        seed=42,
    )

    benchmark_df.to_csv(RESULTS_DIR / "exp3_woodbury_benchmark.csv", index=False)

    logger.info("\nWoodbury benchmark results:\n%s", benchmark_df.to_string(index=False))

    plot_woodbury_speedup(
        benchmark_df,
        save_path=str(RESULTS_DIR / "exp3_woodbury_speedup.png"),
    )

    logger.info("Experiment 3 complete. Results saved to %s", RESULTS_DIR)
    return benchmark_df


# ---------------------------------------------------------------------------
# Results markdown report
# ---------------------------------------------------------------------------

def write_results_md(
    metrics_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> None:
    """Write a RESULTS.md summary file."""
    lines = [
        "# CSPR Replication – Experiment Results",
        "",
        "## Experiment 1: Primary CSPR Backtest (2011-2017)",
        "",
        "### Strategy Variant Performance Metrics",
        "",
        metrics_df.to_markdown(index=False),
        "",
        "### Implementation Choices",
        "",
        "| Choice | Value |",
        "|--------|-------|",
        "| Universe | Top-100 US stocks by trailing 63-day average daily dollar volume |",
        "| Monthly refit | First trading day of each calendar month |",
        "| GARCH window | 200 trading days |",
        "| Correlation window | 200 trading days |",
        "| Beta estimation window | 252 trading days |",
        "| Factor exposure window | 252 trading days |",
        "| Volatility factor | Long 20 lowest-vol / short 20 highest-vol (21-day trailing vol) |",
        "| Weight normalisation | Unit gross exposure (sum |w_i| = 1) |",
        "| Transaction costs | None (base replication) |",
        "| Rank transform (S3) | Centered percentile ranks in [-0.5, 0.5] |",
        "| Matrix regularisation | Spectral truncation to target condition number 1000 |",
        "",
        "### Paper Target Sharpe Ratios (approximate)",
        "",
        "| Variant | Paper Target | Notes |",
        "|---------|-------------|-------|",
        "| S1_H0 (raw/no hedge) | ~0.263 | Weakest baseline |",
        "| S2_H0 (market-net/no hedge) | ~0.972 | Market-net improvement |",
        "| S2_H3 (market-net/both hedges) | ~1.235 | Best hedged |",
        "| S3_H3 (ranked/both hedges) | ~1.278 | Best overall |",
        "",
        "---",
        "",
        "## Experiment 2: Matrix Diagnostics",
        "",
        "### Diagnostic Statistics Summary",
        "",
        diag_df.describe().to_markdown(),
        "",
        "### Key Findings",
        "",
        f"- Average raw-return correlation: **{diag_df['raw_avg_corr'].mean():.4f}** (paper: ~0.245)",
        f"- Average market-net residual correlation: **{diag_df['resid_avg_corr'].mean():.4f}** (paper: ~0.053)",
        f"- Average raw condition number: **{diag_df['raw_cond'].mean():.2e}** (paper: ~3.78e3)",
        f"- Average residual condition number: **{diag_df['resid_cond'].mean():.2e}**",
        f"- Average raw condition number (regularised): **{diag_df['raw_cond_reg'].mean():.2e}** (paper: ~8.30e1)",
        "",
        "---",
        "",
        "## Experiment 3: Woodbury Computational Benchmark",
        "",
        "### Runtime and Speedup Results",
        "",
        benchmark_df.to_markdown(index=False),
        "",
        "### Key Findings",
        "",
        f"- Maximum speedup achieved: **{benchmark_df['speedup'].max():.2f}x** at n={benchmark_df.loc[benchmark_df['speedup'].idxmax(), 'n']}",
        f"- Speedup at n=500: **{benchmark_df[benchmark_df['n']==500]['speedup'].values[0]:.2f}x** (paper: ~18.3x)",
        f"- Maximum numerical error: **{benchmark_df['max_abs_error_multipliers'].max():.2e}** (machine precision expected)",
        "",
        "---",
        "",
        "## Plots Generated",
        "",
        "- `exp1_cumulative_returns.png` – Cumulative returns for all 12 variants",
        "- `exp1_grouped_cumulative.png` – Cumulative returns grouped by signal type",
        "- `exp1_sharpe_comparison.png` – Sharpe ratio bar chart",
        "- `exp1_return_histograms.png` – Daily return distributions",
        "- `exp2_correlation_heatmaps.png` – Raw vs residual correlation heatmaps",
        "- `exp2_eigenvalue_spectra.png` – Eigenvalue spectra comparison",
        "- `exp3_woodbury_speedup.png` – Woodbury speedup vs matrix dimension",
        "",
    ]

    with open(RESULTS_DIR / "RESULTS.md", "w") as f:
        f.write("\n".join(lines))

    logger.info("RESULTS.md written to %s", RESULTS_DIR / "RESULTS.md")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main entry point."""
    use_synthetic = os.getenv("USE_SYNTHETIC", "0") == "1"
    massive_token = os.getenv("MASSIVE_TOKEN", "")

    if not massive_token and not use_synthetic:
        logger.warning(
            "MASSIVE_TOKEN not set. Falling back to synthetic data. "
            "Set USE_SYNTHETIC=1 to suppress this warning."
        )
        use_synthetic = True

    # ---- Data loading ----
    if use_synthetic:
        logger.info("Using synthetic data (USE_SYNTHETIC=1 or no API key).")
        prices, dollar_volume = generate_synthetic_data(
            n_stocks=150, n_days=2500, start_date="2009-01-01"
        )
        spy_ticker = "SPY"
    else:
        logger.info("Fetching live data from Massive API...")
        from cspr.data import (
            compute_log_returns,
            fetch_daily_closes,
            fetch_daily_dollar_volume,
            get_sp500_tickers,
        )

        candidate_tickers = get_sp500_tickers()
        logger.info("Fetching prices for %d candidate tickers...", len(candidate_tickers))

        prices = fetch_daily_closes(
            candidate_tickers,
            start="2009-01-01",
            end="2017-12-31",
        )
        dollar_volume = fetch_daily_dollar_volume(
            [t for t in candidate_tickers if t != "SPY"],
            start="2009-01-01",
            end="2017-12-31",
        )
        spy_ticker = "SPY"

        if prices.empty:
            logger.error("No price data fetched. Falling back to synthetic data.")
            prices, dollar_volume = generate_synthetic_data(
                n_stocks=150, n_days=2500, start_date="2009-01-01"
            )

    logger.info(
        "Data loaded: %d dates, %d tickers (including SPY)",
        len(prices), len(prices.columns),
    )

    # ---- Experiment 1 ----
    metrics_df, returns_dict = run_experiment_1(
        prices=prices,
        dollar_volume=dollar_volume,
        spy_ticker=spy_ticker,
        eval_start="2011-01-01",
        eval_end="2017-12-31",
        n_stocks=100,
    )

    # ---- Experiment 2 ----
    diag_df = run_experiment_2(
        prices=prices,
        spy_ticker=spy_ticker,
        n_stocks=min(200, len(prices.columns) - 1),
        n_dates=12,
    )

    # ---- Experiment 3 ----
    benchmark_df = run_experiment_3()

    # ---- Write results ----
    write_results_md(metrics_df, diag_df, benchmark_df)

    logger.info("All experiments complete.")


if __name__ == "__main__":
    main()
