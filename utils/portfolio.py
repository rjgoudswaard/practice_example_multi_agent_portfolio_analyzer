"""Deterministic portfolio rules: normalising weights, checking and enforcing constraints.

These functions decide whether a portfolio is valid. They are plain Python on
purpose: an LLM may propose weights, but it never gets the final say on limits.
"""

import pandas as pd

TOLERANCE = 1e-6


def normalise_weights(weights: dict[str, float], universe: list[str]) -> dict[str, float]:
    """Keep only known assets, clip negatives to zero (long-only) and scale to sum 1."""
    cleaned = {asset: max(float(weights.get(asset, 0.0)), 0.0) for asset in universe}
    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("The proposed weights contain no positive weight on a known asset")
    return {asset: weight / total for asset, weight in cleaned.items()}


def _group_members(metadata: pd.DataFrame, cap: dict) -> list[str]:
    return list(metadata.index[metadata[cap["column"]] == cap["value"]])


def group_exposures(weights: dict[str, float], metadata: pd.DataFrame, constraints: dict) -> dict[str, float]:
    """Summed weight per capped group, keyed by the cap's name."""
    return {
        cap["name"]: sum(weights.get(asset, 0.0) for asset in _group_members(metadata, cap))
        for cap in constraints["group_caps"]
    }


def check_constraints(weights: dict[str, float], metadata: pd.DataFrame, constraints: dict) -> list[str]:
    """Return a description of every breached constraint (empty list = compliant)."""
    breaches = []
    if constraints.get("long_only") and any(weight < -TOLERANCE for weight in weights.values()):
        breaches.append("Long-only: negative weights present")
    if abs(sum(weights.values()) - 1.0) > TOLERANCE:
        breaches.append(f"Weights sum to {sum(weights.values()):.4f} instead of 1")
    exposures = group_exposures(weights, metadata, constraints)
    for cap in constraints["group_caps"]:
        if exposures[cap["name"]] > cap["max"] + TOLERANCE:
            breaches.append(f"{cap['name']}: {exposures[cap['name']]:.1%} exceeds the {cap['max']:.0%} limit")
    return breaches


def rebalance(
    weights: dict[str, float], metadata: pd.DataFrame, constraints: dict
) -> tuple[dict[str, float], list[str]]:
    """Scale down every group above its cap and move the freed weight to uncapped assets.

    Uncapped assets are those in no capped group (with the default constraints:
    euro-area government bonds and cash). Because they belong to no cap, adding
    weight to them cannot create a new breach, so one pass is enough.
    Returns the new weights and a list of the adjustments made.
    """
    new_weights = dict(weights)
    adjustments = []

    for cap in constraints["group_caps"]:
        members = _group_members(metadata, cap)
        exposure = sum(new_weights[asset] for asset in members)
        if exposure > cap["max"] + TOLERANCE:
            scale = cap["max"] / exposure
            for asset in members:
                new_weights[asset] *= scale
            adjustments.append(f"{cap['name']} scaled from {exposure:.1%} down to {cap['max']:.0%}")

    capped_assets = {asset for cap in constraints["group_caps"] for asset in _group_members(metadata, cap)}
    uncapped = [asset for asset in new_weights if asset not in capped_assets]
    freed = 1.0 - sum(new_weights.values())
    if freed > TOLERANCE:
        if not uncapped:
            raise ValueError("Cannot rebalance: every asset belongs to a capped group")
        uncapped_total = sum(new_weights[asset] for asset in uncapped)
        for asset in uncapped:
            # Pro rata to the existing weights; equal split if none of them is held yet.
            share = new_weights[asset] / uncapped_total if uncapped_total > 0 else 1 / len(uncapped)
            new_weights[asset] += freed * share
        adjustments.append(f"{freed:.1%} moved to assets outside the capped groups")

    return new_weights, adjustments
