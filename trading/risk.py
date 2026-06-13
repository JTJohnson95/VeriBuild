"""Position sizing, stop management, and drawdown circuit breakers."""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional

from trading.config import CONFIG
from trading.logger import get_logger

log = get_logger(__name__)


@dataclass
class StopState:
    """Mutable stop-loss tracker for a single position."""
    ticker: str
    entry_price: float
    hard_stop: float           # Fixed floor; never moves up.
    trailing_stop: float       # Ratchets up as price rises.
    peak_price: float          # Highest price seen since entry.

    def update(self, current_price: float) -> None:
        """Advance the trailing stop if the price has risen."""
        if current_price > self.peak_price:
            self.peak_price = current_price
            new_trail = current_price * (1.0 - CONFIG.trailing_stop_pct)
            if new_trail > self.trailing_stop:
                self.trailing_stop = new_trail

    def is_stopped(self, current_price: float) -> bool:
        """Return True if either stop level has been violated."""
        return current_price <= max(self.hard_stop, self.trailing_stop)

    def effective_stop(self) -> float:
        return max(self.hard_stop, self.trailing_stop)


def calculate_stop_price(
    entry_price: float,
    atr: float,
) -> float:
    """
    Compute the initial hard-stop level as the tighter of:
      • ATR-based stop: entry − (atr_multiplier × ATR)
      • Percentage-based floor: entry × (1 − hard_stop_pct)
    """
    atr_stop = entry_price - CONFIG.atr_stop_multiplier * atr if not math.isnan(atr) else 0.0
    pct_stop = entry_price * (1.0 - CONFIG.hard_stop_pct)
    return max(atr_stop, pct_stop)  # higher value is the tighter (safer) stop


def build_stop_state(entry_price: float, atr: float, ticker: str) -> StopState:
    hard_stop = calculate_stop_price(entry_price, atr)
    trailing_stop = entry_price * (1.0 - CONFIG.trailing_stop_pct)
    return StopState(
        ticker=ticker,
        entry_price=entry_price,
        hard_stop=hard_stop,
        trailing_stop=trailing_stop,
        peak_price=entry_price,
    )


def size_position(
    equity: float,
    entry_price: float,
    stop_price: float,
    weight: float = CONFIG.position_weight,
) -> int:
    """
    Return whole share count using the smaller of:
      • Dollar-weight sizing: equity × weight / entry_price
      • Risk-based sizing: (equity × risk_per_trade) / (entry_price − stop_price)

    This keeps each new trade within the configured risk budget while still
    respecting the target portfolio weight.
    """
    if entry_price <= 0 or stop_price >= entry_price:
        return 0

    weight_shares = math.floor(equity * weight / entry_price)
    risk_per_share = entry_price - stop_price
    risk_shares = math.floor(equity * CONFIG.risk_per_trade / risk_per_share)

    shares = min(weight_shares, risk_shares)
    log.debug(
        "%s sizing: weight=%d risk=%d → %d shares @ $%.2f (stop $%.2f)",
        ticker if (ticker := "?") else "?",
        weight_shares,
        risk_shares,
        shares,
        entry_price,
        stop_price,
    )
    return max(shares, 0)


class DrawdownGuard:
    """Tracks peak equity and enforces daily/drawdown circuit breakers."""

    def __init__(self, initial_equity: float) -> None:
        self._peak_equity = initial_equity
        self._session_open_equity = initial_equity
        self._halted = False

    def update(self, current_equity: float) -> None:
        if current_equity > self._peak_equity:
            self._peak_equity = current_equity

    def reset_session(self, current_equity: float) -> None:
        """Call at market open each day."""
        self._session_open_equity = current_equity
        self._halted = False

    @property
    def halted(self) -> bool:
        return self._halted

    def check(self, current_equity: float) -> bool:
        """
        Evaluate both circuit breakers.
        Returns True (and sets halted) if trading should pause.
        """
        daily_loss = (self._session_open_equity - current_equity) / self._session_open_equity
        peak_drawdown = (self._peak_equity - current_equity) / self._peak_equity

        if daily_loss >= CONFIG.daily_loss_limit:
            log.warning(
                "Daily loss circuit breaker triggered: %.2f%% loss today",
                daily_loss * 100,
            )
            self._halted = True

        if peak_drawdown >= CONFIG.max_drawdown_pct:
            log.warning(
                "Max drawdown circuit breaker triggered: %.2f%% from peak",
                peak_drawdown * 100,
            )
            self._halted = True

        return self._halted
