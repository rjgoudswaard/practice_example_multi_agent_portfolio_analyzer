"""Tests for the deterministic checks on the agents' claims (no model calls)."""

import config
from utils.checks import REPORT_SECTIONS, check_analyst, check_report

UNIVERSE = ["DE_CASH", "US_EQUITY_TECH"]
SIGNALS = [
    {"asset_id": "DE_CASH", "signal": "high", "rationale": "Lowest volatility."},
    {"asset_id": "US_EQUITY_TECH", "signal": "low", "rationale": "Most volatile asset."},
]
CALL_OK = {"tool": "get_asset_statistics", "arguments": {"lookback_days": 63}, "ok": True}


def _check(summary, signals=SIGNALS, tool_calls=(CALL_OK,)):
    return check_analyst(summary, list(signals), list(tool_calls), UNIVERSE, lookback_days=252)


def test_consistent_report_has_no_flags():
    assert _check("The 63-day window confirms the 252-day picture: cash is safest.") == []


def test_claimed_tool_failure_without_any_call_is_flagged():
    # The sentence haiku actually wrote in a run where it never called the tool.
    summary = ("Short-window comparison could not be run because get_asset_statistics was unavailable, "
               "so this report uses only the 252-day figures provided.")
    flags = _check(summary, tool_calls=[])
    assert any("no tool call" in flag for flag in flags)
    assert any("never called" in flag for flag in flags)


def test_claimed_tool_failure_after_a_successful_call_is_flagged():
    flags = _check("The tool failed, so no short-window view is available.")
    assert any("returned data" in flag for flag in flags)


def test_window_that_was_never_computed_is_flagged():
    flags = _check("Over the 30-day window equities fell.")
    assert flags == ["Summary cites a 30-day window, but only 63-day, 252-day statistics were computed."]


def test_window_from_a_failed_call_does_not_count_as_computed():
    failed = {"tool": "get_asset_statistics", "arguments": {"lookback_days": 63}, "ok": False}
    flags = _check("The 63-day window shows calm markets.", tool_calls=[failed])
    assert any("63-day" in flag for flag in flags)


STATE = {
    "asset_stats": [
        {"asset_id": "DE_CASH", "asset_class": "cash", "jurisdiction": "DE", "mean_return": 0.016, "volatility": 0.002},
        {"asset_id": "US_EQUITY_TECH", "asset_class": "equity", "jurisdiction": "US", "mean_return": 0.156,
         "volatility": 0.239},
    ],
    "proposed_weights": {"DE_CASH": 0.7, "US_EQUITY_TECH": 0.3},
    "final_weights": {"DE_CASH": 0.8, "US_EQUITY_TECH": 0.2},
    "exposures": {"Equities": 0.2, "US jurisdiction": 0.2, "Corporate bonds": 0.0},
    "risk_adjustments": ["US jurisdiction scaled from 30.0% down to 20%"],
}


def _draft(text):
    return {
        "headline": text, "key_messages": [], "positioning": "", "main_risks": [], "watch_points": [],
        "sections": [{"section": section, "text": ""} for section in REPORT_SECTIONS],
    }


def test_report_with_supported_percentages_has_no_flags():
    # 80% cash (weight), 20% equities, 40% limit, 15.6% return, 30.0% from the adjustment, 10% decrease.
    text = "Cash is 80% and equities 20.0% against a 40% limit; tech returned 15.6%; US was 30.0%, now 10% lower."
    assert check_report(_draft(text), STATE, config.CONSTRAINTS) == []


def test_report_with_an_invented_percentage_is_flagged():
    flags = check_report(_draft("Equities are 27.5% of the portfolio."), STATE, config.CONSTRAINTS)
    assert flags == ["Headline quotes 27.5%, which matches no figure in the results."]


def test_report_missing_a_section_commentary_is_flagged():
    draft = _draft("")
    draft["sections"] = draft["sections"][1:]
    assert check_report(draft, STATE, config.CONSTRAINTS) == ["The writer gave no commentary for: process."]


def test_missing_unknown_and_duplicate_signals_are_flagged():
    signals = [SIGNALS[0], SIGNALS[0], {"asset_id": "XX_UNKNOWN", "signal": "low", "rationale": ""}]
    flags = _check("Cash is safest.", signals=signals)
    assert any("No signal for 1 asset(s): US_EQUITY_TECH" in flag for flag in flags)
    assert any("outside the universe: XX_UNKNOWN" in flag for flag in flags)
    assert any("More than one signal for: DE_CASH" in flag for flag in flags)
