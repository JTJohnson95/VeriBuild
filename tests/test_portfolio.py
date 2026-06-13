"""Unit tests for portfolio state management."""

import json
import tempfile
from pathlib import Path

import pytest

from trading.portfolio import Portfolio, Position
from trading.config import CONFIG


def _portfolio(cash: float = 10_000.0) -> Portfolio:
    p = Portfolio(cash=cash)
    return p


class TestOpenClose:
    def test_open_reduces_cash(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", shares=10, fill_price=100.0, atr=2.0)
        assert port.cash == pytest.approx(9_000.0)
        assert "AAPL" in port.positions

    def test_close_returns_cash(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", 10, 100.0, 2.0)
        port.close_position("AAPL", 110.0, reason="test")
        assert port.cash == pytest.approx(10_000.0 + 100.0)  # $10 profit × 10 shares
        assert "AAPL" not in port.positions

    def test_open_duplicate_raises(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", 10, 100.0, 2.0)
        with pytest.raises(ValueError, match="already open"):
            port.open_position("AAPL", 5, 100.0, 2.0)

    def test_close_nonexistent_raises(self):
        port = _portfolio(10_000)
        with pytest.raises(ValueError, match="No open position"):
            port.close_position("MSFT", 100.0)

    def test_insufficient_cash_raises(self):
        port = _portfolio(100.0)
        with pytest.raises(ValueError, match="Insufficient cash"):
            port.open_position("AAPL", 100, 100.0, 2.0)


class TestEquity:
    def test_equity_includes_positions(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", 10, 100.0, 2.0)
        prices = {"AAPL": 120.0}
        assert port.equity(prices) == pytest.approx(9_000 + 10 * 120)

    def test_equity_without_positions(self):
        port = _portfolio(10_000)
        assert port.equity({}) == pytest.approx(10_000)


class TestTrailingStops:
    def test_stopped_positions_detected(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", 10, 100.0, 1.0)
        pos = port.positions["AAPL"]
        stop_level = max(pos.stop_hard, pos.stop_trailing)
        stopped = port.positions_stopped({"AAPL": stop_level - 0.01})
        assert "AAPL" in stopped

    def test_not_stopped_above_stop(self):
        port = _portfolio(10_000)
        port.open_position("AAPL", 10, 100.0, 1.0)
        stopped = port.positions_stopped({"AAPL": 100.0})
        assert "AAPL" not in stopped


class TestPersistence:
    def test_save_and_load(self, tmp_path: Path):
        CONFIG.state_file = str(tmp_path / "state.json")
        port = _portfolio(5_000)
        port.open_position("MSFT", 5, 200.0, 3.0)
        port.save()

        port2 = Portfolio(cash=0.0)
        port2.load()
        assert port2.cash == pytest.approx(5_000 - 5 * 200)
        assert "MSFT" in port2.positions
        assert port2.positions["MSFT"].shares == 5
