"""
Execution engine: translates portfolio decisions into broker orders.

The engine is stateless between calls — all mutable state lives in
Portfolio. This separation makes the logic easy to unit-test.
"""

from __future__ import annotations
from typing import Optional

import pandas as pd

from trading.broker import RobinhoodBroker
from trading.portfolio import Portfolio
from trading.risk import size_position, DrawdownGuard
from trading.config import CONFIG
from trading.logger import get_logger

log = get_logger(__name__)


class ExecutionEngine:
    def __init__(self, broker: RobinhoodBroker, portfolio: Portfolio, guard: DrawdownGuard) -> None:
        self.broker = broker
        self.portfolio = portfolio
        self.guard = guard

    # ── Intraday stop monitoring ───────────────────────────────────────────────

    def monitor_stops(self) -> list[str]:
        """
        Fetch current prices for all open positions, update trailing stops,
        and close any that have been stopped out.
        Returns list of tickers that were exited.
        """
        if not self.portfolio.positions:
            return []

        prices: dict[str, float] = {}
        for ticker in list(self.portfolio.positions):
            try:
                prices[ticker] = self.broker.get_quote(ticker)
            except Exception as exc:
                log.warning("Could not fetch quote for %s: %s", ticker, exc)

        self.portfolio.update_stops(prices)
        stopped = self.portfolio.positions_stopped(prices)

        exited = []
        for ticker in stopped:
            price = prices.get(ticker, self.portfolio.positions[ticker].entry_price)
            result = self.broker.sell(ticker, self.portfolio.positions[ticker].shares, reason="stop")
            if result.success:
                self.portfolio.close_position(ticker, result.fill_price, reason="stop")
                exited.append(ticker)
            else:
                log.error("Stop-sell FAILED for %s — will retry next cycle", ticker)

        # Check circuit breakers after any fills.
        current_equity = self.portfolio.equity(prices)
        self.guard.update(current_equity)
        self.guard.check(current_equity)

        return exited

    # ── Weekly rebalance ───────────────────────────────────────────────────────

    def rebalance(self, ranked: pd.DataFrame) -> None:
        """
        Align the portfolio with the top-N momentum leaders:
          1. Exit positions that have dropped out of the target set.
          2. Enter positions in new leaders, sized appropriately.
        """
        if self.guard.halted:
            log.warning("Rebalance skipped — circuit breaker is active")
            return

        target_tickers = self._select_targets(ranked)
        held_tickers = set(self.portfolio.positions.keys())
        to_exit = held_tickers - set(target_tickers)
        to_enter = [t for t in target_tickers if t not in held_tickers]

        log.info(
            "Rebalance: target=%s  exit=%s  enter=%s",
            target_tickers, list(to_exit), to_enter,
        )

        # ── Close dropped positions ────────────────────────────────────────────
        for ticker in to_exit:
            pos = self.portfolio.positions[ticker]
            result = self.broker.sell(ticker, pos.shares, reason="rebalance")
            if result.success:
                self.portfolio.close_position(ticker, result.fill_price, reason="rebalance")
            else:
                log.error("Rebalance exit FAILED for %s", ticker)

        # ── Fetch current prices once to size entries ─────────────────────────
        prices: dict[str, float] = {}
        for t in to_enter:
            try:
                prices[t] = self.broker.get_quote(t)
            except Exception as exc:
                log.warning("Could not quote %s: %s — skipping entry", t, exc)

        # Snapshot equity after exits, before entries.
        all_prices = {**prices, **{t: self.portfolio.positions[t].entry_price for t in held_tickers}}
        equity_now = self.portfolio.equity(all_prices)
        self.guard.update(equity_now)
        if self.guard.check(equity_now):
            log.warning("Circuit breaker tripped mid-rebalance — skipping entries")
            return

        # ── Open new positions ────────────────────────────────────────────────
        for ticker in to_enter:
            if ticker not in prices:
                continue
            entry_price = prices[ticker]
            atr = float(ranked.loc[ticker, "atr"]) if ticker in ranked.index else float("nan")
            from trading.risk import calculate_stop_price
            stop = calculate_stop_price(entry_price, atr)
            shares = size_position(equity_now, entry_price, stop)

            if shares == 0:
                log.warning("%s: position sizing returned 0 shares — skipping", ticker)
                continue

            cost = shares * entry_price
            if cost > self.portfolio.cash:
                log.warning(
                    "%s: insufficient cash ($%.2f needed, $%.2f available)",
                    ticker, cost, self.portfolio.cash,
                )
                continue

            result = self.broker.buy(ticker, shares)
            if result.success:
                self.portfolio.open_position(ticker, result.shares, result.fill_price, atr)
            else:
                log.error("Entry order FAILED for %s", ticker)

        self.portfolio.save()

        # Final summary log.
        final_prices = {**prices, **{t: self.portfolio.positions[t].entry_price for t in self.portfolio.positions}}
        summary = self.portfolio.summary(final_prices)
        log.info(
            "Post-rebalance: equity=$%.2f  cash=$%.2f  positions=%s",
            summary["equity"],
            summary["cash"],
            list(summary["positions"].keys()),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _select_targets(self, ranked: pd.DataFrame) -> list[str]:
        qualified = ranked.dropna(subset=["score"])
        return qualified.head(CONFIG.max_positions).index.tolist()
