"""
Main bot orchestration.

Lifecycle:
  startup → load state → login → schedule loops
  rebalance loop: every Monday at 10:00 ET
  monitor loop:   every 60 s during market hours (stop enforcement)
  shutdown: save state, logout
"""

from __future__ import annotations
import datetime as dt
import signal
import sys
import time
from zoneinfo import ZoneInfo

import schedule

from trading.broker import RobinhoodBroker
from trading.config import CONFIG
from trading.execution import ExecutionEngine
from trading.portfolio import Portfolio
from trading.risk import DrawdownGuard
from trading.screener import screen_and_rank
from trading.logger import get_logger

log = get_logger(__name__)
ET = ZoneInfo("America/New_York")

MARKET_OPEN = dt.time(9, 30)
MARKET_CLOSE = dt.time(16, 0)


def _now_et() -> dt.datetime:
    return dt.datetime.now(ET)


def _is_market_open() -> bool:
    now = _now_et()
    # Crude check — does not account for market holidays.
    if now.weekday() >= 5:  # Saturday or Sunday
        return False
    close_cutoff = (
        dt.datetime.combine(now.date(), MARKET_CLOSE, tzinfo=ET)
        - dt.timedelta(minutes=CONFIG.no_trade_before_close_minutes)
    )
    market_open_dt = dt.datetime.combine(now.date(), MARKET_OPEN, tzinfo=ET)
    return market_open_dt <= now <= close_cutoff


class MomentumBot:
    def __init__(self, initial_cash: float) -> None:
        self.broker = RobinhoodBroker()
        self.portfolio = Portfolio(cash=initial_cash)
        self.guard = DrawdownGuard(initial_cash)
        self.engine = ExecutionEngine(self.broker, self.portfolio, self.guard)
        self._running = False

    # ── Top-level entry points ────────────────────────────────────────────────

    def start(self) -> None:
        """Initialise, schedule loops, and block until shutdown."""
        self._setup_signal_handlers()
        self.broker.login()
        self.portfolio.load()

        schedule.every().monday.at("10:00").do(self._rebalance_job)
        schedule.every(CONFIG.monitor_interval_seconds).seconds.do(self._monitor_job)
        # Reset daily loss tracker each morning.
        schedule.every().day.at("09:31").do(self._session_open_job)

        log.info("Bot started. Paper=%s. Press Ctrl-C to stop.", CONFIG.paper_trading)
        self._running = True
        while self._running:
            schedule.run_pending()
            time.sleep(1)

    def run_rebalance_now(self) -> None:
        """Convenience: trigger a single rebalance cycle immediately (for testing)."""
        self.broker.login()
        self.portfolio.load()
        self._rebalance_job()
        self.portfolio.save()
        self.broker.logout()

    def run_monitor_now(self) -> None:
        """Convenience: trigger a single stop-monitoring pass immediately."""
        self.broker.login()
        self.portfolio.load()
        self._monitor_job()
        self.portfolio.save()
        self.broker.logout()

    # ── Scheduled jobs ────────────────────────────────────────────────────────

    def _rebalance_job(self) -> None:
        if not _is_market_open():
            log.info("Rebalance job skipped — market is not open")
            return
        log.info("=== Weekly rebalance starting ===")
        try:
            ranked = screen_and_rank()
            self.engine.rebalance(ranked)
        except Exception as exc:
            log.exception("Rebalance failed: %s", exc)

    def _monitor_job(self) -> None:
        if not _is_market_open():
            return
        if not self.portfolio.positions:
            return
        try:
            exited = self.engine.monitor_stops()
            if exited:
                self.portfolio.save()
                log.info("Stop exits this cycle: %s", exited)
        except Exception as exc:
            log.exception("Monitor cycle error: %s", exc)

    def _session_open_job(self) -> None:
        """Reset the daily loss circuit breaker at market open."""
        prices = {
            t: self.broker.get_quote(t)
            for t in self.portfolio.positions
        }
        equity = self.portfolio.equity(prices)
        self.guard.reset_session(equity)
        log.info("Session open — equity=$%.2f, daily loss guard reset", equity)

    # ── Shutdown ──────────────────────────────────────────────────────────────

    def _setup_signal_handlers(self) -> None:
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    def _handle_shutdown(self, _sig, _frame) -> None:
        log.info("Shutdown signal received — saving state and exiting")
        self._running = False
        self.portfolio.save()
        self.broker.logout()
        sys.exit(0)
