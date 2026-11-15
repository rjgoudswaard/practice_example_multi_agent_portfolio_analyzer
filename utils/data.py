"""Data loading. Every loader takes `as_of` and never returns later data (no look-ahead)."""

import pandas as pd

import config


def read_assets(as_of: str | None = None) -> pd.DataFrame:
    """Daily index levels, one column per asset, up to and including `as_of`.

    `as_of` may be a non-trading day (e.g. a Saturday): the last row is then
    the last trading day before it.
    """
    if not config.ASSETS_FILE.exists():
        raise FileNotFoundError(
            f"{config.ASSETS_FILE} not found. Create practice data with: python -m utils.make_practice_data"
        )
    prices = pd.read_csv(config.ASSETS_FILE, index_col="date", parse_dates=True).sort_index()
    if as_of is not None:
        prices = prices.loc[: pd.Timestamp(as_of)]
    return prices


def read_assets_metadata() -> pd.DataFrame:
    """One row per asset, indexed by asset_id: name, asset_class, jurisdiction, currency."""
    return pd.read_csv(config.ASSETS_METADATA_FILE, index_col="asset_id")
