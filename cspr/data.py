"""
Data acquisition module.

Fetches daily adjusted close prices for US equities and SPY using the
Massive REST API.  All data is returned as pandas DataFrames indexed by
date (UTC-normalised, business-day frequency).
"""

from __future__ import annotations

import os
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from massive import RESTClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_client() -> RESTClient:
    """Return an authenticated Massive REST client."""
    api_key = os.getenv("MASSIVE_TOKEN")
    if not api_key:
        raise EnvironmentError("MASSIVE_TOKEN environment variable is not set.")
    return RESTClient(api_key=api_key)


def fetch_daily_closes(
    tickers: List[str],
    start: str,
    end: str,
    adjusted: bool = True,
) -> pd.DataFrame:
    """
    Fetch daily adjusted close prices for a list of tickers.

    Parameters
    ----------
    tickers : list of str
        Ticker symbols to fetch.
    start : str
        Start date in 'YYYY-MM-DD' format.
    end : str
        End date in 'YYYY-MM-DD' format.
    adjusted : bool
        If True, use adjusted close (vw as proxy when adj_close unavailable).

    Returns
    -------
    pd.DataFrame
        Wide DataFrame with dates as index and tickers as columns.
        Missing values are NaN.
    """
    client = _get_client()
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start,
                to=end,
                limit=50000,
                adjusted=adjusted,
            ):
                aggs.append(a)

            if not aggs:
                logger.warning("No data returned for %s", ticker)
                continue

            dates = pd.to_datetime([a.timestamp for a in aggs], unit="ms", utc=True).normalize()
            closes = [a.close for a in aggs]
            series = pd.Series(closes, index=dates, name=ticker)
            series = series[~series.index.duplicated(keep="last")]
            frames[ticker] = series

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to fetch %s: %s", ticker, exc)

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)
    return df


def fetch_daily_volume(
    tickers: List[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Fetch daily trading volume (shares) for a list of tickers.

    Returns
    -------
    pd.DataFrame
        Wide DataFrame with dates as index and tickers as columns.
    """
    client = _get_client()
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start,
                to=end,
                limit=50000,
                adjusted=True,
            ):
                aggs.append(a)

            if not aggs:
                continue

            dates = pd.to_datetime([a.timestamp for a in aggs], unit="ms", utc=True).normalize()
            vols = [a.volume for a in aggs]
            series = pd.Series(vols, index=dates, name=ticker)
            series = series[~series.index.duplicated(keep="last")]
            frames[ticker] = series

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to fetch volume for %s: %s", ticker, exc)

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)
    return df


def fetch_daily_dollar_volume(
    tickers: List[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Fetch daily dollar volume (vwap * volume) for a list of tickers.

    Returns
    -------
    pd.DataFrame
        Wide DataFrame with dates as index and tickers as columns.
    """
    client = _get_client()
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        try:
            aggs = []
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=1,
                timespan="day",
                from_=start,
                to=end,
                limit=50000,
                adjusted=True,
            ):
                aggs.append(a)

            if not aggs:
                continue

            dates = pd.to_datetime([a.timestamp for a in aggs], unit="ms", utc=True).normalize()
            dv = [a.vwap * a.volume if a.vwap and a.volume else np.nan for a in aggs]
            series = pd.Series(dv, index=dates, name=ticker)
            series = series[~series.index.duplicated(keep="last")]
            frames[ticker] = series

        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to fetch dollar volume for %s: %s", ticker, exc)

    if not frames:
        return pd.DataFrame()

    df = pd.DataFrame(frames)
    df.index = df.index.tz_localize(None)
    df.sort_index(inplace=True)
    return df


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from a price DataFrame.

    r_{t,i} = log(P_{t,i} / P_{t-1,i})

    Parameters
    ----------
    prices : pd.DataFrame
        Wide price DataFrame (dates x tickers).

    Returns
    -------
    pd.DataFrame
        Log-return DataFrame of the same shape (first row is NaN).
    """
    return np.log(prices / prices.shift(1))


def get_sp500_tickers() -> List[str]:
    """
    Return a hard-coded list of large-cap US equity tickers used as the
    candidate universe.  This list covers the most liquid names over the
    2010-2018 period and is used when a live screener is unavailable.

    Returns
    -------
    list of str
    """
    # Large-cap US equities – broad candidate pool for liquidity ranking
    tickers = [
        "AAPL", "MSFT", "AMZN", "GOOGL", "GOOG", "META", "BRK.B", "JPM",
        "JNJ", "V", "PG", "UNH", "HD", "MA", "DIS", "BAC", "NVDA", "ADBE",
        "NFLX", "CRM", "PYPL", "INTC", "CMCSA", "PFE", "T", "VZ", "KO",
        "PEP", "MRK", "ABT", "TMO", "ABBV", "COST", "WMT", "CVX", "XOM",
        "NKE", "MCD", "LLY", "MDT", "BMY", "AMGN", "GILD", "BIIB", "ISRG",
        "REGN", "VRTX", "ILMN", "CELG", "ALXN", "QCOM", "TXN", "AVGO",
        "MU", "AMAT", "LRCX", "KLAC", "MCHP", "ADI", "XLNX", "WDC",
        "STX", "HPQ", "DELL", "IBM", "ORCL", "SAP", "ACN", "INFY",
        "WFC", "C", "GS", "MS", "USB", "PNC", "AXP", "BLK", "SCHW",
        "COF", "MET", "PRU", "AIG", "TRV", "ALL", "CB", "MMC", "AON",
        "SPG", "AMT", "CCI", "EQIX", "PLD", "PSA", "EQR", "AVB",
        "GE", "MMM", "HON", "UTX", "BA", "LMT", "RTX", "NOC", "GD",
        "CAT", "DE", "EMR", "ETN", "PH", "ROK", "ITW", "DOV", "FTV",
        "UPS", "FDX", "CSX", "NSC", "UNP", "DAL", "UAL", "AAL", "LUV",
        "F", "GM", "TM", "HMC", "TSLA", "AZO", "ORLY", "AAP", "GPC",
        "LOW", "TGT", "DLTR", "DG", "KR", "SYY", "MKC", "GIS", "K",
        "CPB", "HRL", "SJM", "CAG", "MO", "PM", "BTI", "RAI", "LO",
        "CVS", "WBA", "MCK", "ABC", "CAH", "HUM", "CI", "AET", "CNC",
        "MOH", "WCG", "DVA", "HCA", "THC", "UHS", "LPNT", "CYH",
        "SLB", "HAL", "BKR", "NOV", "FTI", "MRO", "APA", "DVN", "EOG",
        "PXD", "COP", "OXY", "VLO", "PSX", "MPC", "HES", "NBL",
        "FCX", "NEM", "AEM", "GG", "ABX", "KGC", "AU", "HL",
        "DD", "DOW", "LYB", "PPG", "SHW", "ECL", "APD", "LIN", "PX",
        "NUE", "STLD", "X", "AK", "CLF", "AA", "CENX",
        "AME", "ROP", "IEX", "IDEX", "XYL", "FLOW", "REXNORD",
        "ZTS", "IDEXX", "MASI", "HOLX", "VAR", "STE", "HSIC",
        "CTSH", "FISV", "FIS", "GPN", "VNTV", "WEX", "EVERI",
        "EA", "ATVI", "TTWO", "ZNGA", "GLUU",
        "SBUX", "CMG", "YUM", "QSR", "DPZ", "JACK", "CAKE",
        "MAR", "HLT", "H", "IHG", "WH", "CHH",
        "WYNN", "LVS", "MGM", "CZR", "PENN",
        "TWX", "CBS", "VIAB", "FOX", "FOXA", "NWSA", "NWS",
        "CHTR", "DISH", "SIRI", "LBTYA", "LBTYK",
        "AMG", "IVZ", "TROW", "BEN", "LM", "WETF",
        "ICE", "CME", "CBOE", "NDAQ", "MKTX",
        "SPY",  # market proxy – kept in candidate list, filtered out of stock universe
    ]
    # Remove duplicates while preserving order
    seen: set[str] = set()
    unique: List[str] = []
    for t in tickers:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def select_top_n_by_adv(
    dollar_volume: pd.DataFrame,
    date: pd.Timestamp,
    n: int = 100,
    lookback: int = 63,
    exclude: Optional[List[str]] = None,
) -> List[str]:
    """
    Select the top-n stocks by trailing average daily dollar volume (ADV).

    Parameters
    ----------
    dollar_volume : pd.DataFrame
        Daily dollar volume (dates x tickers).
    date : pd.Timestamp
        Reference date (inclusive).
    n : int
        Number of stocks to select.
    lookback : int
        Number of trading days for ADV calculation.
    exclude : list of str, optional
        Tickers to exclude (e.g. ETFs, SPY).

    Returns
    -------
    list of str
        Tickers of the top-n stocks by ADV.
    """
    exclude = exclude or []
    hist = dollar_volume.loc[:date].tail(lookback)
    adv = hist.mean()
    adv = adv.drop(labels=[t for t in exclude if t in adv.index], errors="ignore")
    adv = adv.dropna()
    top = adv.nlargest(n).index.tolist()
    return top
