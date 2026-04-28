"""
Main backtest engine for Experiment 1.

Runs the full CSPR pipeline over 2011-2017 for 12 strategy variants
(3 signals × 4 hedge configurations) on a dynamic universe of 100 most
traded US stocks.

Implementation choices (documented):
  - Universe: top-100 by trailing 63-day average daily dollar volume
  - Monthly refit: first trading day of each calendar month
  - GARCH window: 200 trading days
  - Correlation window: 200 trading days
  - Beta estimation window: 252 trading days
  - Factor exposure window: 252 trading days
  - Volatility factor: long 20 lowest-vol / short 20 highest-vol stocks
    sorted by 21-day trailing realized volatility
  - Weight normalisation: unit gross exposure (sum |w_i| = 1)
  - No transaction costs
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from cspr.garch_utils import GARCHStateTracker
from cspr.portfolio import PortfolioBuilder, compute_vol_factor_returns
from cspr.signals import CSPRSignalBuilder
from cspr.universe import DynamicUniverse, get_monthly_refit_dates

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backtest runner
# ---------------------------------------------------------------------------

class CSPRBacktest:
    """
    Full CSPR backtest pipeline.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices (dates x tickers), including SPY.
    dollar_volume : pd.DataFrame
        Daily dollar volume (dates x tickers), excluding SPY.
    spy_ticker : str
        Ticker for the market proxy (default 'SPY').
    eval_start : str
        Start of the evaluation period (YYYY-MM-DD).
    eval_end : str
        End of the evaluation period (YYYY-MM-DD).
    n_stocks : int
        Universe size.
    garch_window : int
        GARCH fitting window.
    corr_window : int
        Correlation matrix estimation window.
    beta_window : int
        Market-beta estimation window.
    exposure_window : int
        Factor-exposure estimation window.
    vol_lookback : int
        Volatility factor lookback.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        dollar_volume: pd.DataFrame,
        spy_ticker: str = "SPY",
        eval_start: str = "2011-01-01",
        eval_end: str = "2017-12-31",
        n_stocks: int = 100,
        garch_window: int = 200,
        corr_window: int = 200,
        beta_window: int = 252,
        exposure_window: int = 252,
        vol_lookback: int = 21,
    ) -> None:
        self.prices = prices.sort_index()
        self.dollar_volume = dollar_volume.sort_index()
        self.spy_ticker = spy_ticker
        self.eval_start = pd.Timestamp(eval_start)
        self.eval_end = pd.Timestamp(eval_end)
        self.n_stocks = n_stocks
        self.garch_window = garch_window
        self.corr_window = corr_window
        self.beta_window = beta_window
        self.exposure_window = exposure_window
        self.vol_lookback = vol_lookback

        # Derived
        self.log_returns = np.log(prices / prices.shift(1))
        self.market_returns = self.log_returns[spy_ticker].dropna()
        self.stock_prices = prices.drop(columns=[spy_ticker], errors="ignore")
        self.stock_returns = self.log_returns.drop(columns=[spy_ticker], errors="ignore")

    def run(self) -> Dict[str, pd.Series]:
        """
        Execute the full backtest and return daily portfolio returns for
        all 12 strategy variants.

        Returns
        -------
        dict
            Keys like 'S1_H0', 'S1_H1', ... → daily return Series.
        """
        trading_dates = self.log_returns.index
        refit_dates = get_monthly_refit_dates(
            trading_dates, self.eval_start, self.eval_end
        )

        # Warm-up: need at least max(garch_window, corr_window, beta_window) days
        warmup = max(self.garch_window, self.corr_window, self.beta_window,
                     self.exposure_window) + 10

        # Compute volatility factor returns over full history
        logger.info("Computing volatility factor returns...")
        vol_factor = compute_vol_factor_returns(
            self.stock_returns,
            vol_lookback=self.vol_lookback,
        )

        # Initialise components
        garch_tracker = GARCHStateTracker()
        signal_builder = CSPRSignalBuilder(
            garch_tracker=garch_tracker,
            corr_window=self.corr_window,
            beta_window=self.beta_window,
        )
        portfolio_builder = PortfolioBuilder(
            vol_lookback=self.vol_lookback,
            exposure_window=self.exposure_window,
        )
        universe_manager = DynamicUniverse(
            n_stocks=self.n_stocks,
            exclude=[self.spy_ticker],
        )

        # Storage
        variant_names = [
            f"{s}_{h}" for s in ["S1", "S2", "S3"] for h in ["H0", "H1", "H2", "H3"]
        ]
        daily_returns: Dict[str, List[Tuple[pd.Timestamp, float]]] = {
            v: [] for v in variant_names
        }

        # Evaluation dates
        eval_dates = trading_dates[
            (trading_dates >= self.eval_start) & (trading_dates <= self.eval_end)
        ]

        current_universe: List[str] = []
        current_weights: Dict[str, pd.Series] = {}
        last_refit_date: Optional[pd.Timestamp] = None

        logger.info("Starting backtest: %s to %s", self.eval_start, self.eval_end)
        n_eval = len(eval_dates)

        refit_dates_set = set(refit_dates)

        for i, date in enumerate(eval_dates):
            if i % 250 == 0:
                logger.info("  Progress: %d/%d (%.0f%%)", i, n_eval, 100 * i / n_eval)
            is_refit = (date in refit_dates_set) or (last_refit_date is None)

            # ---- Monthly refit ----
            if is_refit:
                logger.debug("Refit on %s", date)

                # Update universe
                current_universe = universe_manager.update(
                    date,
                    self.stock_prices,
                    self.dollar_volume,
                )

                if not current_universe:
                    logger.warning("Empty universe on %s", date)
                    continue

                # Refit GARCH
                garch_tracker.refit(
                    self.stock_returns[current_universe],
                    fit_date=date,
                    window=self.garch_window,
                )
                last_refit_date = date

            if not current_universe:
                continue

            # ---- Daily GARCH state update ----
            r_today = self.stock_returns.loc[date]
            garch_tracker.step(r_today)

            # ---- Signal computation ----
            # Use history up to (but not including) date for signal,
            # then apply weights to next-day return.
            # For signal computation we use returns up to date t (inclusive)
            # and apply weights to t+1 return (strict out-of-sample).
            returns_hist = self.stock_returns.loc[:date]
            market_hist = self.market_returns.loc[:date]
            vol_factor_hist = vol_factor.loc[:date]

            r_mkt_t = float(self.market_returns.get(date, np.nan))
            r_t = self.stock_returns.loc[date].reindex(current_universe)

            try:
                signals = signal_builder.compute_signals(
                    date=date,
                    universe=current_universe,
                    returns_hist=returns_hist[current_universe],
                    market_returns_hist=market_hist,
                    r_t=r_t,
                    r_mkt_t=r_mkt_t,
                    force_refit=is_refit,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Signal computation failed on %s: %s", date, exc)
                continue

            # ---- Portfolio construction ----
            try:
                current_weights = portfolio_builder.build_weights(
                    date=date,
                    signals=signals,
                    returns_hist=returns_hist[current_universe],
                    market_returns_hist=market_hist,
                    vol_factor_hist=vol_factor_hist,
                    force_refit=is_refit,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Portfolio construction failed on %s: %s", date, exc)
                continue

            # ---- Apply weights to next-day return ----
            # Find next trading date
            date_loc = trading_dates.get_loc(date)
            if date_loc + 1 >= len(trading_dates):
                continue
            next_date = trading_dates[date_loc + 1]

            if next_date > self.eval_end:
                continue

            next_returns = self.stock_returns.loc[next_date]

            for variant, weights in current_weights.items():
                if weights.empty:
                    continue
                # Align weights with available next-day returns
                common = weights.index.intersection(next_returns.index)
                if len(common) == 0:
                    continue
                w = weights.reindex(common).fillna(0.0)
                r = next_returns.reindex(common).fillna(0.0)
                port_ret = float(w @ r)
                daily_returns[variant].append((next_date, port_ret))

        # Convert to Series
        result: Dict[str, pd.Series] = {}
        for variant, records in daily_returns.items():
            if records:
                dates_list, rets_list = zip(*records)
                result[variant] = pd.Series(rets_list, index=pd.DatetimeIndex(dates_list))
            else:
                result[variant] = pd.Series(dtype=float)

        logger.info("Backtest complete. Variants: %s", list(result.keys()))
        return result


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_performance_metrics(
    returns: pd.Series,
    annualisation: int = 252,
) -> Dict[str, float]:
    """
    Compute key performance metrics for a daily return series.

    Parameters
    ----------
    returns : pd.Series
        Daily portfolio return series.
    annualisation : int
        Number of trading days per year.

    Returns
    -------
    dict
        Keys: sharpe_ratio, annualised_return, annualised_vol,
              max_drawdown, return_per_trade, n_trades.
    """
    r = returns.dropna()
    if len(r) < 2:
        return {
            "sharpe_ratio": np.nan,
            "annualised_return": np.nan,
            "annualised_vol": np.nan,
            "max_drawdown": np.nan,
            "return_per_trade": np.nan,
            "n_trades": 0,
        }

    mean_daily = r.mean()
    std_daily = r.std(ddof=1)
    sharpe = (mean_daily / std_daily) * np.sqrt(annualisation) if std_daily > 0 else np.nan

    ann_ret = mean_daily * annualisation
    ann_vol = std_daily * np.sqrt(annualisation)

    # Max drawdown
    cum = (1 + r).cumprod()
    rolling_max = cum.cummax()
    drawdown = (cum - rolling_max) / rolling_max
    max_dd = float(drawdown.min())

    # Return per trade: mean return on non-zero days
    nonzero = r[r != 0.0]
    rpt = float(nonzero.mean()) if len(nonzero) > 0 else np.nan
    n_trades = len(nonzero)

    return {
        "sharpe_ratio": float(sharpe),
        "annualised_return": float(ann_ret),
        "annualised_vol": float(ann_vol),
        "max_drawdown": float(max_dd),
        "return_per_trade": float(rpt),
        "n_trades": int(n_trades),
    }


def compute_holding_period(weights_history: List[pd.Series]) -> float:
    """
    Estimate average holding period in days from a sequence of daily
    weight vectors.

    Holding period ≈ 1 / (average daily portfolio turnover / 2)

    Parameters
    ----------
    weights_history : list of pd.Series
        Daily weight vectors.

    Returns
    -------
    float
        Estimated holding period in days.
    """
    if len(weights_history) < 2:
        return np.nan

    turnovers = []
    for i in range(1, len(weights_history)):
        w_prev = weights_history[i - 1]
        w_curr = weights_history[i]
        common = w_prev.index.union(w_curr.index)
        diff = (w_curr.reindex(common).fillna(0.0) - w_prev.reindex(common).fillna(0.0)).abs().sum()
        turnovers.append(diff)

    avg_turnover = np.mean(turnovers)
    if avg_turnover < 1e-10:
        return np.nan
    return 2.0 / avg_turnover
