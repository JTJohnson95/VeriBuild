"""Unit tests for risk management."""

import pytest
from trading.risk import (
    calculate_stop_price,
    build_stop_state,
    size_position,
    StopState,
    DrawdownGuard,
)
from trading.config import CONFIG


class TestStopPrice:
    def test_pct_floor_tighter_than_atr(self):
        entry = 100.0
        tiny_atr = 0.01  # ATR-based stop would be barely below entry
        stop = calculate_stop_price(entry, tiny_atr)
        # pct floor = 100 * (1 - 0.08) = 92; ATR stop = 100 - 0.02 = 99.98 → tighter
        assert stop == pytest.approx(entry - CONFIG.atr_stop_multiplier * tiny_atr, rel=1e-6)

    def test_atr_stop_tighter_than_pct(self):
        entry = 100.0
        huge_atr = 20.0  # ATR stop = 100 - 40 = 60; pct stop = 92
        stop = calculate_stop_price(entry, huge_atr)
        # pct stop (92) is higher (tighter) than ATR stop (60)
        assert stop == pytest.approx(entry * (1 - CONFIG.hard_stop_pct), rel=1e-6)

    def test_nan_atr_falls_back_to_pct(self):
        stop = calculate_stop_price(100.0, float("nan"))
        assert stop == pytest.approx(100.0 * (1 - CONFIG.hard_stop_pct))


class TestStopState:
    def test_trailing_stop_ratchets_up(self):
        state = build_stop_state(entry_price=100.0, atr=1.0, ticker="TEST")
        state.update(110.0)
        assert state.trailing_stop > state.entry_price * (1 - CONFIG.trailing_stop_pct)
        assert state.peak_price == 110.0

    def test_trailing_stop_does_not_drop(self):
        state = build_stop_state(entry_price=100.0, atr=1.0, ticker="TEST")
        state.update(110.0)
        high_trail = state.trailing_stop
        state.update(95.0)  # price falls — stop should not move down
        assert state.trailing_stop == pytest.approx(high_trail)

    def test_is_stopped_hard(self):
        state = build_stop_state(entry_price=100.0, atr=1.0, ticker="TEST")
        # Price drops below hard stop immediately
        assert state.is_stopped(state.hard_stop - 0.01)

    def test_is_stopped_trailing(self):
        state = build_stop_state(entry_price=100.0, atr=0.1, ticker="TEST")
        state.update(150.0)
        trail = state.trailing_stop
        assert state.is_stopped(trail - 0.01)

    def test_not_stopped_above_stop(self):
        state = build_stop_state(entry_price=100.0, atr=1.0, ticker="TEST")
        assert not state.is_stopped(100.0)


class TestSizePosition:
    def test_basic_sizing(self):
        shares = size_position(
            equity=10_000,
            entry_price=100.0,
            stop_price=92.0,  # $8 risk per share
            weight=0.20,
        )
        # weight: 10000*0.20/100=20 shares; risk: 10000*0.01/8=12 shares → min=12
        assert shares == 12

    def test_zero_risk_per_share(self):
        shares = size_position(10_000, 100.0, 100.0)  # stop == entry
        assert shares == 0

    def test_stop_above_entry(self):
        shares = size_position(10_000, 100.0, 110.0)  # stop > entry (invalid)
        assert shares == 0


class TestDrawdownGuard:
    def test_daily_loss_triggers_halt(self):
        guard = DrawdownGuard(initial_equity=10_000)
        guard.reset_session(10_000)
        # 3.5% daily loss > 3% limit
        assert guard.check(9_650) is True
        assert guard.halted is True

    def test_peak_drawdown_triggers_halt(self):
        guard = DrawdownGuard(initial_equity=10_000)
        guard.reset_session(10_000)
        guard.update(12_000)  # new peak
        # 18% drawdown from peak > 15% limit
        assert guard.check(9_840) is True
        assert guard.halted is True

    def test_no_halt_within_limits(self):
        guard = DrawdownGuard(initial_equity=10_000)
        guard.reset_session(10_000)
        assert guard.check(9_800) is False  # 2% daily loss < 3% limit
        assert guard.halted is False

    def test_reset_clears_halt(self):
        guard = DrawdownGuard(initial_equity=10_000)
        guard.reset_session(10_000)
        guard.check(9_650)  # trigger
        assert guard.halted is True
        guard.reset_session(9_650)  # new session
        assert guard.halted is False
