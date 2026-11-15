"""Tests for the deterministic checks on the analyst's claims (no model calls)."""

from utils.checks import check_analyst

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


def test_missing_unknown_and_duplicate_signals_are_flagged():
    signals = [SIGNALS[0], SIGNALS[0], {"asset_id": "XX_UNKNOWN", "signal": "low", "rationale": ""}]
    flags = _check("Cash is safest.", signals=signals)
    assert any("No signal for 1 asset(s): US_EQUITY_TECH" in flag for flag in flags)
    assert any("outside the universe: XX_UNKNOWN" in flag for flag in flags)
    assert any("More than one signal for: DE_CASH" in flag for flag in flags)
