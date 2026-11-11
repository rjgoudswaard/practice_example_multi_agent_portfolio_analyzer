"""Tests for the deterministic parts. They make no model calls."""

import pandas as pd

import config
from utils.data import read_assets, read_assets_metadata
from utils.metrics import asset_statistics
from utils.portfolio import check_constraints, normalise_weights, rebalance


def test_read_assets_has_no_look_ahead():
    prices = read_assets(as_of="2026-01-31")  # a Saturday
    assert prices.index.max() == pd.Timestamp("2026-01-30")


def test_statistics_cover_the_whole_universe():
    stats = asset_statistics(read_assets(as_of="2025-10-31"), config.LOOKBACK_DAYS)
    assert len(stats) == 23
    assert (stats["volatility"] > 0).all()


def test_normalise_weights_drops_unknown_and_negative():
    weights = normalise_weights({"A": 3, "B": -1, "UNKNOWN": 5}, universe=["A", "B", "C"])
    assert weights == {"A": 1.0, "B": 0.0, "C": 0.0}


def test_rebalance_fixes_every_breach():
    metadata = read_assets_metadata()
    # Everything in US equities and US corporate bonds: breaches all three caps.
    weights = normalise_weights({"US_EQUITY_TECH": 0.7, "US_CORP_HY": 0.3}, list(metadata.index))
    assert len(check_constraints(weights, metadata, config.CONSTRAINTS)) == 3

    rebalanced, adjustments = rebalance(weights, metadata, config.CONSTRAINTS)

    assert check_constraints(rebalanced, metadata, config.CONSTRAINTS) == []
    assert adjustments


def test_rebalance_leaves_a_compliant_portfolio_alone():
    metadata = read_assets_metadata()
    weights = normalise_weights({"DE_GOV_1_3Y": 0.6, "FR_CASH": 0.4}, list(metadata.index))
    rebalanced, adjustments = rebalance(weights, metadata, config.CONSTRAINTS)
    assert rebalanced == weights
    assert adjustments == []
