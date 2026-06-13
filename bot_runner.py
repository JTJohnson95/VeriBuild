#!/usr/bin/env python3
"""
Momentum Trading Bot — entry point.

Usage examples:

  # Start in paper-trading mode (default), run full scheduling loop:
  python bot_runner.py --cash 5000

  # Force a single rebalance cycle right now and exit:
  python bot_runner.py --cash 5000 --mode rebalance

  # Run one stop-monitoring pass and exit:
  python bot_runner.py --cash 5000 --mode monitor

  # Print the current momentum rankings and exit (no trading):
  python bot_runner.py --mode screen

  # Live trading:
  PAPER_TRADING=false python bot_runner.py --cash 5000
"""

import argparse
import sys

from trading.config import CONFIG
from trading.logger import get_logger

log = get_logger("runner")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Momentum stock trading bot")
    parser.add_argument(
        "--cash",
        type=float,
        default=5000.0,
        help="Starting cash / account size in USD (default: 5000)",
    )
    parser.add_argument(
        "--mode",
        choices=["run", "rebalance", "monitor", "screen"],
        default="run",
        help=(
            "run: full scheduling loop  |  "
            "rebalance: single rebalance and exit  |  "
            "monitor: single stop-check and exit  |  "
            "screen: print rankings and exit"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mode = args.mode
    cash = args.cash

    log.info(
        "Starting momentum bot | mode=%s | cash=$%.2f | paper=%s",
        mode,
        cash,
        CONFIG.paper_trading,
    )

    if mode == "screen":
        from trading.screener import screen_and_rank
        ranked = screen_and_rank()
        qualified = ranked.dropna(subset=["score"])
        print("\n── Momentum Rankings ─────────────────────────────────")
        print(qualified.head(20)[["score", "roc_21", "roc_63", "roc_126", "last_price", "adv"]].to_string())
        print("──────────────────────────────────────────────────────\n")
        return

    from trading.bot import MomentumBot
    bot = MomentumBot(initial_cash=cash)

    if mode == "rebalance":
        bot.run_rebalance_now()
    elif mode == "monitor":
        bot.run_monitor_now()
    else:
        bot.start()   # blocks until Ctrl-C


if __name__ == "__main__":
    main()
