"""Portfolio state: positions, cash, P&L, and persistence."""

from __future__ import annotations
import json
import datetime as dt
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from trading.config import CONFIG
from trading.risk import StopState, build_stop_state
from trading.logger import get_logger

log = get_logger(__name__)


@dataclass
class Position:
    ticker: str
    shares: int
    entry_price: float
    entry_date: str          # ISO date string
    cost_basis: float        # entry_price × shares
    stop_hard: float
    stop_trailing: float
    peak_price: float

    # ── Derived ──────────────────────────────────────────────────────────────
    def market_value(self, price: float) -> float:
        return self.shares * price

    def unrealised_pnl(self, price: float) -> float:
        return self.market_value(price) - self.cost_basis

    def unrealised_pnl_pct(self, price: float) -> float:
        return self.unrealised_pnl(price) / self.cost_basis if self.cost_basis else 0.0

    def to_stop_state(self) -> StopState:
        return StopState(
            ticker=self.ticker,
            entry_price=self.entry_price,
            hard_stop=self.stop_hard,
            trailing_stop=self.stop_trailing,
            peak_price=self.peak_price,
        )

    def sync_from_stop(self, state: StopState) -> None:
        self.stop_trailing = state.trailing_stop
        self.peak_price = state.peak_price

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(**d)


class Portfolio:
    """
    In-memory portfolio state with JSON persistence.

    Tracks cash, open positions, and realised P&L.
    All mutation goes through the public API so state stays consistent.
    """

    def __init__(self, cash: float) -> None:
        self.cash: float = cash
        self.positions: dict[str, Position] = {}
        self.realised_pnl: float = 0.0
        self._state_path = Path(CONFIG.state_file)

    # ── Equity ────────────────────────────────────────────────────────────────

    def equity(self, prices: dict[str, float]) -> float:
        mktval = sum(
            p.market_value(prices.get(t, p.entry_price))
            for t, p in self.positions.items()
        )
        return self.cash + mktval

    # ── Mutations ─────────────────────────────────────────────────────────────

    def open_position(
        self,
        ticker: str,
        shares: int,
        fill_price: float,
        atr: float,
    ) -> Position:
        if ticker in self.positions:
            raise ValueError(f"Position already open for {ticker}")
        cost = shares * fill_price
        if cost > self.cash:
            raise ValueError(
                f"Insufficient cash: need ${cost:.2f}, have ${self.cash:.2f}"
            )

        stop = build_stop_state(fill_price, atr, ticker)
        pos = Position(
            ticker=ticker,
            shares=shares,
            entry_price=fill_price,
            entry_date=dt.date.today().isoformat(),
            cost_basis=cost,
            stop_hard=stop.hard_stop,
            stop_trailing=stop.trailing_stop,
            peak_price=fill_price,
        )
        self.positions[ticker] = pos
        self.cash -= cost
        log.info(
            "OPEN  %-6s  %d shares @ $%.2f  stop $%.2f  cash $%.2f",
            ticker, shares, fill_price, stop.effective_stop(), self.cash,
        )
        return pos

    def close_position(
        self,
        ticker: str,
        fill_price: float,
        reason: str = "",
    ) -> float:
        pos = self.positions.pop(ticker, None)
        if pos is None:
            raise ValueError(f"No open position for {ticker}")
        proceeds = pos.shares * fill_price
        pnl = proceeds - pos.cost_basis
        self.cash += proceeds
        self.realised_pnl += pnl
        log.info(
            "CLOSE %-6s  %d shares @ $%.2f  P&L $%+.2f (%.1f%%)  reason=%s",
            ticker, pos.shares, fill_price, pnl, pnl / pos.cost_basis * 100, reason,
        )
        return pnl

    def update_stops(self, prices: dict[str, float]) -> None:
        """Ratchet trailing stops for all positions given current prices."""
        for ticker, pos in self.positions.items():
            price = prices.get(ticker)
            if price is None:
                continue
            stop_state = pos.to_stop_state()
            stop_state.update(price)
            pos.sync_from_stop(stop_state)

    # ── Queries ───────────────────────────────────────────────────────────────

    def positions_stopped(self, prices: dict[str, float]) -> list[str]:
        """Return tickers whose current price has breached their stop level."""
        stopped = []
        for ticker, pos in self.positions.items():
            price = prices.get(ticker)
            if price is None:
                continue
            stop_state = pos.to_stop_state()
            if stop_state.is_stopped(price):
                stopped.append(ticker)
        return stopped

    def summary(self, prices: dict[str, float]) -> dict:
        eq = self.equity(prices)
        positions_detail = {}
        for t, p in self.positions.items():
            px = prices.get(t, p.entry_price)
            positions_detail[t] = {
                "shares": p.shares,
                "entry": round(p.entry_price, 2),
                "current": round(px, 2),
                "pnl_pct": round(p.unrealised_pnl_pct(px) * 100, 2),
                "stop": round(max(p.stop_hard, p.stop_trailing), 2),
            }
        return {
            "equity": round(eq, 2),
            "cash": round(self.cash, 2),
            "realised_pnl": round(self.realised_pnl, 2),
            "positions": positions_detail,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self) -> None:
        data = {
            "cash": self.cash,
            "realised_pnl": self.realised_pnl,
            "positions": {t: p.to_dict() for t, p in self.positions.items()},
            "saved_at": dt.datetime.utcnow().isoformat(),
        }
        self._state_path.write_text(json.dumps(data, indent=2))
        log.debug("Portfolio state saved to %s", self._state_path)

    def load(self) -> None:
        if not self._state_path.exists():
            log.info("No state file found at %s — starting fresh", self._state_path)
            return
        try:
            data = json.loads(self._state_path.read_text())
            self.cash = data["cash"]
            self.realised_pnl = data.get("realised_pnl", 0.0)
            self.positions = {
                t: Position.from_dict(p)
                for t, p in data.get("positions", {}).items()
            }
            log.info(
                "Loaded portfolio state: cash=$%.2f  %d open positions",
                self.cash, len(self.positions),
            )
        except Exception as exc:
            log.error("Failed to load portfolio state: %s", exc)
