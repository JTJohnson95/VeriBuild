"""Momentum signal calculation."""

from __future__ import annotations
import numpy as np
import pandas as pd

from trading.config import CONFIG
from trading.logger import get_logger

log = get_logger(__name__)


def rate_of_change(prices: pd.Series, window: int, skip: int = 0) -> float:
    """
    Return the percentage price change over `window` days, excluding
    the most recent `skip` days (skip-month effect to avoid mean reversion).
    Returns NaN if there is insufficient history.
    """
    series = prices.dropna()
    n = len(series)
    if n < window + skip + 1:
        return float("nan")
    end_idx = n - 1 - skip
    start_idx = end_idx - window
    if start_idx < 0:
        return float("nan")
    return (series.iloc[end_idx] / series.iloc[start_idx]) - 1.0


def compute_atr(ohlcv: pd.DataFrame, period: int = 14) -> float:
    """Average True Range over `period` days."""
    high = ohlcv["High"]
    low = ohlcv["Low"]
    close = ohlcv["Close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period).mean().iloc[-1]
    return float(atr) if not np.isnan(atr) else float("nan")


def compute_adv(ohlcv: pd.DataFrame, period: int = 20) -> float:
    """Average daily dollar volume over the last `period` days."""
    dv = ohlcv["Close"] * ohlcv["Volume"]
    return float(dv.tail(period).mean())


def above_trend_filter(ohlcv: pd.DataFrame, sma_period: int = 200) -> bool:
    """True when the most recent close is above its N-day SMA."""
    closes = ohlcv["Close"].dropna()
    if len(closes) < sma_period:
        return False
    sma = closes.tail(sma_period).mean()
    return float(closes.iloc[-1]) > float(sma)


def composite_momentum_score(
    ohlcv: pd.DataFrame,
    windows: list[int] | None = None,
    weights: list[float] | None = None,
    skip: int | None = None,
) -> float:
    """
    Weighted average of multi-period ROC values.
    Higher score ⟹ stronger momentum.
    Returns NaN if any component cannot be computed.
    """
    windows = windows or CONFIG.momentum_windows
    weights = weights or CONFIG.momentum_weights
    skip = skip if skip is not None else CONFIG.skip_days

    closes = ohlcv["Close"]
    score = 0.0
    for w, wt in zip(windows, weights):
        roc = rate_of_change(closes, w, skip)
        if np.isnan(roc):
            return float("nan")
        score += roc * wt
    return score


def rank_universe(
    price_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    Score and rank every ticker in `price_data`.

    Returns a DataFrame indexed by ticker with columns:
        score, roc_21, roc_63, roc_126, adv, atr, above_trend, last_price
    Sorted descending by score. Tickers failing the trend or liquidity
    filter receive NaN scores and are placed at the bottom.
    """
    records = []
    for ticker, ohlcv in price_data.items():
        try:
            last_price = float(ohlcv["Close"].iloc[-1])
            adv = compute_adv(ohlcv)
            atr = compute_atr(ohlcv, CONFIG.atr_period)
            trend_ok = above_trend_filter(ohlcv, CONFIG.trend_sma_period)
            liq_ok = adv >= CONFIG.min_adv_dollars
            price_ok = last_price >= CONFIG.min_price

            roc_21 = rate_of_change(ohlcv["Close"], 21, CONFIG.skip_days)
            roc_63 = rate_of_change(ohlcv["Close"], 63, CONFIG.skip_days)
            roc_126 = rate_of_change(ohlcv["Close"], 126, CONFIG.skip_days)
            score = composite_momentum_score(ohlcv) if (trend_ok and liq_ok and price_ok) else float("nan")

            records.append(
                {
                    "ticker": ticker,
                    "score": score,
                    "roc_21": roc_21,
                    "roc_63": roc_63,
                    "roc_126": roc_126,
                    "adv": adv,
                    "atr": atr,
                    "above_trend": trend_ok,
                    "last_price": last_price,
                }
            )
        except Exception as exc:
            log.debug("Skipping %s during ranking: %s", ticker, exc)

    df = pd.DataFrame(records).set_index("ticker")
    df.sort_values("score", ascending=False, inplace=True)
    return df
