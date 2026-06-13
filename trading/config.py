"""Central configuration for the momentum trading bot."""

from __future__ import annotations
from dataclasses import dataclass, field
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class MomentumConfig:
    # ── Universe ──────────────────────────────────────────────────────────────
    # Lookback windows in trading days used for the composite momentum score.
    momentum_windows: list[int] = field(default_factory=lambda: [21, 63, 126])
    # Weights must sum to 1.0 and correspond to momentum_windows order.
    momentum_weights: list[float] = field(default_factory=lambda: [0.40, 0.35, 0.25])
    # Skip the most recent N days to avoid short-term mean reversion.
    skip_days: int = 5
    # Trend filter: price must be above its N-day SMA.
    trend_sma_period: int = 200
    # Minimum average dollar volume (ADV) filter ($).
    min_adv_dollars: float = 10_000_000
    # Minimum share price.
    min_price: float = 10.0

    # ── Portfolio construction ────────────────────────────────────────────────
    max_positions: int = 5
    # Fraction of equity allocated to each position (equal-weight by default).
    position_weight: float = 0.20
    # Rebalance day of week: 0=Monday … 4=Friday
    rebalance_weekday: int = 0
    # Rebalance time (24h, Eastern). Wait until market has been open 30 min.
    rebalance_hour: int = 10
    rebalance_minute: int = 0

    # ── Risk management ───────────────────────────────────────────────────────
    # ATR multiplier for the initial hard stop below entry price.
    atr_stop_multiplier: float = 2.0
    # ATR period for stop calculation.
    atr_period: int = 14
    # Absolute hard-stop floor regardless of ATR (fraction of entry price).
    hard_stop_pct: float = 0.08
    # Trailing stop: percentage decline from the position's peak price.
    trailing_stop_pct: float = 0.12
    # Fraction of account equity risked per trade (for Kelly-style sizing).
    risk_per_trade: float = 0.01
    # Daily loss limit: halt new entries if daily P&L < this fraction of equity.
    daily_loss_limit: float = 0.03
    # Peak drawdown circuit breaker: pause bot until recovery.
    max_drawdown_pct: float = 0.15

    # ── Intraday monitoring ───────────────────────────────────────────────────
    # How often to poll stop conditions during market hours (seconds).
    monitor_interval_seconds: int = 60
    # Do not trade in the last N minutes of the session.
    no_trade_before_close_minutes: int = 30

    # ── Infrastructure ────────────────────────────────────────────────────────
    paper_trading: bool = field(
        default_factory=lambda: os.getenv("PAPER_TRADING", "true").lower() == "true"
    )
    state_file: str = field(
        default_factory=lambda: os.getenv("STATE_FILE", "./portfolio_state.json")
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )

    def __post_init__(self) -> None:
        assert len(self.momentum_windows) == len(self.momentum_weights), (
            "momentum_windows and momentum_weights must have the same length"
        )
        assert abs(sum(self.momentum_weights) - 1.0) < 1e-9, (
            "momentum_weights must sum to 1.0"
        )
        assert 0 < self.max_positions <= 10
        assert 0 < self.position_weight <= 1.0


# Singleton used throughout the application.
CONFIG = MomentumConfig()
