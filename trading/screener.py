"""Universe screening and momentum ranking."""

from __future__ import annotations
import pandas as pd

from trading.config import CONFIG
from trading.data import get_sp500_tickers, fetch_price_history
from trading.signals import rank_universe
from trading.logger import get_logger

log = get_logger(__name__)

# Total calendar days to request so we have enough trading days for 126-day momentum.
# 126 trading days ≈ 180 calendar days. Add 80 extra for the SMA-200 filter.
_LOOKBACK_CALENDAR_DAYS = 260 + 80 + CONFIG.skip_days * 2


def screen_and_rank() -> pd.DataFrame:
    """
    Full pipeline: fetch universe → download history → apply filters → rank.

    Returns a DataFrame (from signals.rank_universe) sorted by momentum score.
    The top CONFIG.max_positions rows are the target portfolio.
    """
    tickers = get_sp500_tickers()
    log.info("Screening %d tickers …", len(tickers))

    price_data = fetch_price_history(tickers, lookback_days=_LOOKBACK_CALENDAR_DAYS)
    ranked = rank_universe(price_data)

    qualified = ranked.dropna(subset=["score"])
    disqualified = ranked[ranked["score"].isna()]
    log.info(
        "Ranking complete: %d qualified, %d disqualified (trend/liquidity/price)",
        len(qualified),
        len(disqualified),
    )

    if not qualified.empty:
        top5 = qualified.head(5)
        log.info(
            "Top 5 momentum leaders:\n%s",
            top5[["score", "roc_21", "roc_63", "roc_126", "last_price"]].to_string(
                float_format=lambda x: f"{x:.4f}"
            ),
        )

    return ranked


def get_target_tickers(ranked: pd.DataFrame) -> list[str]:
    """Return the top-N tickers that pass all filters."""
    qualified = ranked.dropna(subset=["score"])
    return qualified.head(CONFIG.max_positions).index.tolist()
