"""Market data fetching with caching."""

from __future__ import annotations
import datetime as dt
import threading
from functools import lru_cache
from typing import Optional

import pandas as pd
import yfinance as yf

from trading.logger import get_logger

log = get_logger(__name__)

# S&P 500 tickers used as the default universe.
# Fetched once at startup and cached for the session.
_SP500_CACHE: list[str] = []
_SP500_LOCK = threading.Lock()


def get_sp500_tickers() -> list[str]:
    global _SP500_CACHE
    with _SP500_LOCK:
        if _SP500_CACHE:
            return _SP500_CACHE
        try:
            table = pd.read_html(
                "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", header=0
            )[0]
            tickers = table["Symbol"].str.replace(".", "-", regex=False).tolist()
            _SP500_CACHE = tickers
            log.info("Loaded %d S&P 500 tickers from Wikipedia", len(tickers))
            return tickers
        except Exception as exc:
            log.error("Failed to fetch S&P 500 list: %s — using fallback", exc)
            # Minimal fallback universe for resilience.
            fallback = [
                "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA",
                "BRK-B", "JPM", "V", "UNH", "XOM", "LLY", "AVGO", "MA",
                "JNJ", "HD", "MRK", "ABBV", "CVX", "PG", "COST", "ADBE",
                "CRM", "AMD", "NFLX", "TMO", "ACN", "LIN", "MCD", "ORCL",
                "ABT", "DHR", "TXN", "PM", "WMT", "BAC", "INTC", "RTX",
                "NEE", "QCOM", "LOW", "UPS", "SPGI", "INTU", "AMAT", "HON",
                "MS", "GS", "CAT", "NOW", "ISRG", "ELV", "BLK", "DE",
                "VRTX", "ADI", "SYK", "REGN", "ZTS", "GILD", "MO", "C",
                "AXP", "MMC", "CB", "PLD", "TJX", "BSX", "MDLZ", "SBUX",
                "EOG", "NOC", "CME", "SO", "DUK", "CL", "KLAC", "MCHP",
                "LRCX", "PANW", "SNPS", "CDNS", "MCO", "MET", "ETN", "HCA",
                "APD", "FCX", "PSA", "PGR", "HLT", "ITW", "TGT", "WM",
                "AFL", "NSC", "GD", "CSX", "SLB", "EMR", "USB", "TFC",
                "F", "GM", "PYPL", "UBER", "SQ", "RBLX", "COIN", "DKNG",
            ]
            _SP500_CACHE = fallback
            return fallback


def fetch_price_history(
    tickers: list[str],
    lookback_days: int = 260,
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV history for a list of tickers.
    Returns a dict of {ticker: DataFrame(Open, High, Low, Close, Volume)}.
    """
    end = dt.date.today()
    start = end - dt.timedelta(days=lookback_days)

    log.info(
        "Fetching price history for %d symbols (%s → %s)",
        len(tickers),
        start,
        end,
    )

    raw = yf.download(
        tickers,
        start=start.isoformat(),
        end=end.isoformat(),
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    result: dict[str, pd.DataFrame] = {}
    if len(tickers) == 1:
        # yfinance returns a flat DataFrame when only one ticker is requested.
        df = raw.dropna(how="all")
        if not df.empty:
            result[tickers[0]] = df
        return result

    for ticker in tickers:
        try:
            df = raw[ticker].dropna(how="all")
            if df.empty or len(df) < 60:
                continue
            result[ticker] = df
        except (KeyError, AttributeError):
            continue

    log.info("Received usable history for %d / %d symbols", len(result), len(tickers))
    return result


def get_latest_quote(ticker: str) -> Optional[float]:
    """Return the most recent close price for a single ticker."""
    try:
        info = yf.Ticker(ticker).fast_info
        return float(info.last_price)
    except Exception as exc:
        log.warning("Could not fetch quote for %s: %s", ticker, exc)
        return None
