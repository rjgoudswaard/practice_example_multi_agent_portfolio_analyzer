"""Deterministic statistics on asset prices."""

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def asset_statistics(prices: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """Annualised mean return, volatility and a Sharpe-like score per asset.

    Uses the last `lookback_days` daily returns in `prices`. The score is
    mean return divided by volatility (no risk-free rate subtracted).
    """
    returns = prices.pct_change().dropna().tail(lookback_days)
    stats = pd.DataFrame(
        {
            "mean_return": returns.mean() * TRADING_DAYS_PER_YEAR,
            "volatility": returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
        }
    )
    stats["sharpe_like"] = stats["mean_return"] / stats["volatility"]
    stats.index.name = "asset_id"
    return stats.round(4)
