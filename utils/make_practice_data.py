"""Generate SYNTHETIC practice data shaped like the hackathon asset files.

Run once:  python -m utils.make_practice_data

Writes `data/assets.csv` (daily index levels, one column per asset) and
`data/assets-metadata.csv` (one row per asset). The numbers are simulated
random walks, not market data: they are only good for exercising the code.
The real file layout is unknown until the event, so only `utils/data.py`
should depend on it.
"""

import numpy as np
import pandas as pd

import config

START, END = "2018-01-02", "2026-03-31"
SEED = 42

# Annual drift, annual volatility and loading on the class-wide factor, per asset class.
CLASS_PARAMETERS = {
    "cash": {"drift": 0.015, "volatility": 0.002, "factor_loading": 0.3},
    "government_bond": {"drift": 0.020, "volatility": 0.050, "factor_loading": 0.8},
    "corporate_bond": {"drift": 0.030, "volatility": 0.060, "factor_loading": 0.7},
    "equity": {"drift": 0.070, "volatility": 0.180, "factor_loading": 0.8},
}

# (asset_id, name, asset_class, jurisdiction, currency, volatility multiplier)
UNIVERSE = [
    ("DE_GOV_1_3Y", "Germany government bonds 1-3y", "government_bond", "DE", "EUR", 0.3),
    ("DE_GOV_7_10Y", "Germany government bonds 7-10y", "government_bond", "DE", "EUR", 1.2),
    ("FR_GOV_1_3Y", "France government bonds 1-3y", "government_bond", "FR", "EUR", 0.3),
    ("FR_GOV_7_10Y", "France government bonds 7-10y", "government_bond", "FR", "EUR", 1.3),
    ("IT_GOV_1_3Y", "Italy government bonds 1-3y", "government_bond", "IT", "EUR", 0.5),
    ("IT_GOV_7_10Y", "Italy government bonds 7-10y", "government_bond", "IT", "EUR", 1.7),
    ("US_GOV_1_3Y", "US Treasuries 1-3y", "government_bond", "US", "USD", 0.3),
    ("US_GOV_7_10Y", "US Treasuries 7-10y", "government_bond", "US", "USD", 1.4),
    ("DE_CORP_IG", "Germany corporate bonds investment grade", "corporate_bond", "DE", "EUR", 0.9),
    ("FR_CORP_IG", "France corporate bonds investment grade", "corporate_bond", "FR", "EUR", 0.9),
    ("IT_CORP_IG", "Italy corporate bonds investment grade", "corporate_bond", "IT", "EUR", 1.1),
    ("US_CORP_IG", "US corporate bonds investment grade", "corporate_bond", "US", "USD", 1.1),
    ("US_CORP_HY", "US corporate bonds high yield", "corporate_bond", "US", "USD", 1.6),
    ("DE_EQUITY", "Germany equities", "equity", "DE", "EUR", 1.0),
    ("FR_EQUITY", "France equities", "equity", "FR", "EUR", 1.0),
    ("IT_EQUITY", "Italy equities", "equity", "IT", "EUR", 1.2),
    ("US_EQUITY_LARGE", "US equities large cap", "equity", "US", "USD", 0.9),
    ("US_EQUITY_SMALL", "US equities small cap", "equity", "US", "USD", 1.2),
    ("US_EQUITY_TECH", "US equities technology", "equity", "US", "USD", 1.4),
    ("DE_CASH", "Germany short-term rate", "cash", "DE", "EUR", 1.0),
    ("FR_CASH", "France short-term rate", "cash", "FR", "EUR", 1.0),
    ("IT_CASH", "Italy short-term rate", "cash", "IT", "EUR", 1.0),
    ("US_CASH", "US short-term rate", "cash", "US", "USD", 1.2),
]


def make_practice_data() -> None:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range(START, END, name="date")
    n_days = len(dates)

    # One shared random factor per asset class makes assets of a class move together.
    class_factors = {name: rng.standard_normal(n_days) for name in CLASS_PARAMETERS}

    prices = {}
    for asset_id, _, asset_class, _, _, vol_multiplier in UNIVERSE:
        p = CLASS_PARAMETERS[asset_class]
        loading = p["factor_loading"]
        own_noise = rng.standard_normal(n_days)
        shocks = loading * class_factors[asset_class] + np.sqrt(1 - loading**2) * own_noise
        daily_volatility = p["volatility"] * vol_multiplier / np.sqrt(252)
        daily_returns = p["drift"] / 252 + daily_volatility * shocks
        prices[asset_id] = 100 * np.cumprod(1 + daily_returns)

    metadata = pd.DataFrame(
        [row[:5] for row in UNIVERSE],
        columns=["asset_id", "name", "asset_class", "jurisdiction", "currency"],
    )

    config.DATA_DIR.mkdir(exist_ok=True)
    pd.DataFrame(prices, index=dates).round(4).to_csv(config.ASSETS_FILE)
    metadata.to_csv(config.ASSETS_METADATA_FILE, index=False)
    print(f"Wrote {n_days} days x {len(UNIVERSE)} assets to {config.DATA_DIR}")


if __name__ == "__main__":
    make_practice_data()
