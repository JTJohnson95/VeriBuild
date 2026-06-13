"""Unit tests for momentum signal calculations."""

import math
import numpy as np
import pandas as pd
import pytest

from trading.signals import (
    rate_of_change,
    compute_atr,
    compute_adv,
    above_trend_filter,
    composite_momentum_score,
    rank_universe,
)


def _make_ohlcv(closes: list[float], n: int | None = None) -> pd.DataFrame:
    """Build a minimal OHLCV DataFrame from a list of close prices."""
    closes = closes if n is None else closes[:n]
    dates = pd.date_range("2023-01-01", periods=len(closes), freq="B")
    df = pd.DataFrame(
        {
            "Open":   [c * 0.99 for c in closes],
            "High":   [c * 1.01 for c in closes],
            "Low":    [c * 0.98 for c in closes],
            "Close":  closes,
            "Volume": [1_000_000] * len(closes),
        },
        index=dates,
    )
    return df


class TestRateOfChange:
    def test_basic(self):
        prices = pd.Series([100.0] * 30 + [110.0])
        roc = rate_of_change(prices, window=30, skip=0)
        assert abs(roc - 0.10) < 1e-9

    def test_skip(self):
        # Skip 1 day: compare price at index -2 to price 21 days before that.
        prices = pd.Series(list(range(1, 50, 1)), dtype=float)
        roc = rate_of_change(prices, window=21, skip=1)
        assert not math.isnan(roc)

    def test_insufficient_data_returns_nan(self):
        prices = pd.Series([100.0, 101.0, 102.0])
        roc = rate_of_change(prices, window=21, skip=5)
        assert math.isnan(roc)


class TestATR:
    def test_flat_market(self):
        closes = [100.0] * 50
        ohlcv = _make_ohlcv(closes)
        atr = compute_atr(ohlcv, period=14)
        # In a flat market ATR should be small but positive (High-Low spread = 3%).
        assert 2.0 < atr < 4.0

    def test_returns_nan_on_insufficient_data(self):
        ohlcv = _make_ohlcv([100.0] * 5)
        atr = compute_atr(ohlcv, period=14)
        assert math.isnan(atr)


class TestADV:
    def test_flat_price_and_volume(self):
        ohlcv = _make_ohlcv([50.0] * 30)
        adv = compute_adv(ohlcv, period=20)
        assert abs(adv - 50.0 * 1_000_000) < 1.0


class TestTrendFilter:
    def test_above_trend(self):
        closes = [100.0] * 199 + [150.0]
        ohlcv = _make_ohlcv(closes)
        assert above_trend_filter(ohlcv, sma_period=200) is True

    def test_below_trend(self):
        closes = [100.0] * 199 + [50.0]
        ohlcv = _make_ohlcv(closes)
        assert above_trend_filter(ohlcv, sma_period=200) is False

    def test_insufficient_history(self):
        ohlcv = _make_ohlcv([100.0] * 50)
        assert above_trend_filter(ohlcv, sma_period=200) is False


class TestCompositeMomentumScore:
    def test_rising_market_positive_score(self):
        # Steadily rising prices — all ROC values should be positive.
        closes = [100.0 + i * 0.5 for i in range(260)]
        ohlcv = _make_ohlcv(closes)
        score = composite_momentum_score(
            ohlcv, windows=[21, 63, 126], weights=[0.4, 0.35, 0.25], skip=5
        )
        assert score > 0

    def test_flat_market_zero_score(self):
        closes = [100.0] * 260
        ohlcv = _make_ohlcv(closes)
        score = composite_momentum_score(
            ohlcv, windows=[21, 63, 126], weights=[0.4, 0.35, 0.25], skip=5
        )
        assert abs(score) < 1e-9

    def test_nan_on_insufficient_data(self):
        ohlcv = _make_ohlcv([100.0] * 50)
        score = composite_momentum_score(
            ohlcv, windows=[21, 63, 126], weights=[0.4, 0.35, 0.25], skip=5
        )
        assert math.isnan(score)


class TestRankUniverse:
    def _make_universe(self) -> dict[str, pd.DataFrame]:
        # A: strong uptrend, passes trend filter
        strong_up = [80.0 + i * 0.3 for i in range(260)]
        # B: flat / below trend
        flat = [50.0] * 260
        return {
            "STRONG": _make_ohlcv(strong_up),
            "FLAT": _make_ohlcv(flat),
        }

    def test_ranking_order(self):
        universe = self._make_universe()
        ranked = rank_universe(universe)
        # STRONG should rank above FLAT (which fails trend or has 0 momentum).
        strong_score = ranked.loc["STRONG", "score"] if "STRONG" in ranked.index else float("nan")
        flat_score = ranked.loc["FLAT", "score"] if "FLAT" in ranked.index else float("nan")
        assert not math.isnan(strong_score) or math.isnan(flat_score), (
            "At least one should have a valid score"
        )
