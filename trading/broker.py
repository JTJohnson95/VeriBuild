"""
Robinhood broker abstraction.

Real mode  → uses the robin_stocks library (username/password + optional MFA).
Paper mode → simulates fills at the last available price with no real orders.

The interface is intentionally narrow: the rest of the bot only calls the
public methods here and never touches robin_stocks directly, making it easy
to swap in any other broker or the Robinhood MCP server.
"""

from __future__ import annotations
import os
import time
from typing import Optional

import pyotp

from trading.config import CONFIG
from trading.logger import get_logger

log = get_logger(__name__)


class OrderResult:
    __slots__ = ("ticker", "side", "shares", "fill_price", "order_id", "success")

    def __init__(
        self,
        ticker: str,
        side: str,
        shares: int,
        fill_price: float,
        order_id: str = "",
        success: bool = True,
    ) -> None:
        self.ticker = ticker
        self.side = side
        self.shares = shares
        self.fill_price = fill_price
        self.order_id = order_id
        self.success = success

    def __repr__(self) -> str:
        return (
            f"OrderResult({self.side} {self.shares}×{self.ticker} "
            f"@ ${self.fill_price:.2f} id={self.order_id})"
        )


class RobinhoodBroker:
    """
    Thin wrapper around robin_stocks with an integrated paper-trading mode.

    Usage:
        broker = RobinhoodBroker()
        broker.login()
        result = broker.buy("AAPL", 10)
        result = broker.sell("AAPL", 10)
    """

    def __init__(self, paper: bool | None = None) -> None:
        self.paper = CONFIG.paper_trading if paper is None else paper
        self._rh = None   # lazy import to avoid import error when paper trading

    # ── Authentication ────────────────────────────────────────────────────────

    def login(self) -> None:
        if self.paper:
            log.info("PAPER TRADING MODE — no real orders will be placed")
            return

        import robin_stocks.robinhood as rh
        self._rh = rh

        username = os.environ.get("RH_USERNAME", "")
        password = os.environ.get("RH_PASSWORD", "")
        totp_secret = os.environ.get("RH_TOTP_SECRET", "")
        mfa_code = os.environ.get("RH_MFA_CODE", "")

        if not username or not password:
            raise EnvironmentError(
                "RH_USERNAME and RH_PASSWORD must be set in environment / .env"
            )

        if totp_secret:
            mfa_code = pyotp.TOTP(totp_secret).now()
            log.debug("Generated TOTP code for 2FA")

        rh.login(
            username=username,
            password=password,
            mfa_code=mfa_code if mfa_code else None,
            store_session=True,
            expiresIn=86400,
        )
        log.info("Logged in to Robinhood as %s", username)

    def logout(self) -> None:
        if self._rh is not None:
            try:
                self._rh.logout()
            except Exception:
                pass

    # ── Account info ──────────────────────────────────────────────────────────

    def get_equity(self) -> float:
        """Return current total account equity."""
        if self.paper:
            raise RuntimeError("Call portfolio.equity() in paper mode")
        try:
            profile = self._rh.load_portfolio_profile()
            return float(profile["equity"])
        except Exception as exc:
            log.error("Could not fetch equity: %s", exc)
            raise

    def get_cash(self) -> float:
        """Return buying power (settled cash)."""
        if self.paper:
            raise RuntimeError("Call portfolio.cash in paper mode")
        try:
            profile = self._rh.profiles.load_account_profile()
            return float(profile["buying_power"])
        except Exception as exc:
            log.error("Could not fetch buying power: %s", exc)
            raise

    def get_quote(self, ticker: str) -> float:
        """Return the latest mark price for a ticker."""
        if self.paper:
            # Delegate to yfinance in paper mode.
            from trading.data import get_latest_quote
            price = get_latest_quote(ticker)
            if price is None:
                raise ValueError(f"No quote available for {ticker}")
            return price
        try:
            quote = self._rh.get_latest_price(ticker, includeExtendedHours=False)
            return float(quote[0])
        except Exception as exc:
            log.error("Quote fetch failed for %s: %s", ticker, exc)
            raise

    def get_open_positions(self) -> dict[str, int]:
        """Return {ticker: shares} for all live Robinhood positions."""
        if self.paper:
            return {}
        try:
            positions = self._rh.get_open_stock_positions()
            result: dict[str, int] = {}
            for p in positions:
                sym = self._rh.get_symbol_by_url(p["instrument"])
                result[sym] = int(float(p["quantity"]))
            return result
        except Exception as exc:
            log.error("Could not fetch positions: %s", exc)
            raise

    # ── Order execution ───────────────────────────────────────────────────────

    def buy(self, ticker: str, shares: int) -> OrderResult:
        """Place a market buy order."""
        if shares <= 0:
            raise ValueError(f"shares must be positive, got {shares}")

        price = self.get_quote(ticker)

        if self.paper:
            log.info("[PAPER] BUY  %d × %s @ $%.2f", shares, ticker, price)
            return OrderResult(ticker, "buy", shares, price, "paper", True)

        try:
            order = self._rh.order_buy_market(ticker, shares)
            fill = self._await_fill(order["id"])
            log.info("LIVE BUY  %d × %s @ $%.2f  id=%s", shares, ticker, fill, order["id"])
            return OrderResult(ticker, "buy", shares, fill, order["id"], True)
        except Exception as exc:
            log.error("Buy order failed for %s: %s", ticker, exc)
            return OrderResult(ticker, "buy", shares, price, "", False)

    def sell(self, ticker: str, shares: int, reason: str = "") -> OrderResult:
        """Place a market sell order."""
        if shares <= 0:
            raise ValueError(f"shares must be positive, got {shares}")

        price = self.get_quote(ticker)

        if self.paper:
            log.info("[PAPER] SELL %d × %s @ $%.2f  reason=%s", shares, ticker, price, reason)
            return OrderResult(ticker, "sell", shares, price, "paper", True)

        try:
            order = self._rh.order_sell_market(ticker, shares)
            fill = self._await_fill(order["id"])
            log.info("LIVE SELL %d × %s @ $%.2f  id=%s  reason=%s", shares, ticker, fill, order["id"], reason)
            return OrderResult(ticker, "sell", shares, fill, order["id"], True)
        except Exception as exc:
            log.error("Sell order failed for %s: %s", ticker, exc)
            return OrderResult(ticker, "sell", shares, price, "", False)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _await_fill(self, order_id: str, timeout: int = 30) -> float:
        """Poll until a market order is filled and return the average fill price."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            order = self._rh.get_stock_order_info(order_id)
            state = order.get("state")
            if state == "filled":
                avg = order.get("average_price") or order.get("price", "0")
                return float(avg)
            if state in ("cancelled", "failed"):
                raise RuntimeError(f"Order {order_id} ended in state '{state}'")
            time.sleep(1)
        raise TimeoutError(f"Order {order_id} not filled within {timeout}s")
