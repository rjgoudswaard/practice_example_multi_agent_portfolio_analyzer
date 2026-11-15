"""Test the graph wiring and the report with the LLM nodes replaced by stubs (no model calls)."""

import config
import systems.workflow as workflow_module
from systems.state import RunContext
from utils.checks import REPORT_SECTIONS
from utils.data import read_assets_metadata
from utils.portfolio import check_constraints, normalise_weights
from utils.report import build_report


def _stub_run(monkeypatch) -> dict:
    """Run the real graph with stub LLM nodes; the proposal breaches the equity and US caps."""
    universe = list(read_assets_metadata().index)

    def fake_analyst(state, runtime):
        return {"analyst_summary": "stub", "signals": []}

    def fake_portfolio_manager(state, runtime):
        # Everything in US technology equities: breaches the equity and the US cap.
        return {"proposed_weights": normalise_weights({"US_EQUITY_TECH": 1.0}, universe), "pm_rationale": "stub"}

    def fake_risk_manager(state, runtime):
        return {"risk_commentary": "stub"}

    def fake_report_writer(state, runtime):
        draft = {
            "headline": "stub headline",
            "key_messages": [{"text": "Equities are capped at 40%.", "sources": ["risk_review"]}],
            "positioning": "stub",
            "main_risks": ["stub"],
            "watch_points": ["stub"],
            "sections": [{"section": section, "text": "stub"} for section in REPORT_SECTIONS],
        }
        return {"report_draft": draft, "report_flags": []}

    monkeypatch.setattr(workflow_module, "analyst_node", fake_analyst)
    monkeypatch.setattr(workflow_module, "portfolio_manager_node", fake_portfolio_manager)
    monkeypatch.setattr(workflow_module, "risk_manager_node", fake_risk_manager)
    monkeypatch.setattr(workflow_module, "report_writer_node", fake_report_writer)

    context = RunContext(
        reporting_date="2025-10-31",
        model="unused",
        lookback_days=config.LOOKBACK_DAYS,
        constraints=config.CONSTRAINTS,
        max_rebalances=1,
    )
    return workflow_module.build_workflow().invoke({}, context=context)


def test_breaching_proposal_is_rebalanced_and_approved(monkeypatch):
    result = _stub_run(monkeypatch)

    assert result["rebalance_count"] == 1
    assert result["risk_adjustments"]
    assert result["approved"] is True
    assert check_constraints(result["final_weights"], read_assets_metadata(), config.CONSTRAINTS) == []

    # The trace reducer appended one entry per node run, so the loop is visible.
    path = [entry["node"] for entry in result["trace"]]
    assert path == [
        "statistics", "analyst", "portfolio_manager", "risk_review", "rebalance", "risk_review", "risk_manager",
        "report_writer",
    ]
    assert result["trace"][3]["breaches"]       # first review found breaches
    assert result["trace"][5]["breaches"] == []  # second review found none


def test_report_is_built(monkeypatch, tmp_path):
    result = _stub_run(monkeypatch)
    result["reporting_date"] = "2025-10-31"  # added by core/run.py in a real run

    path = tmp_path / "report.pdf"
    build_report(result, path)
    assert path.read_bytes().startswith(b"%PDF")

    # Fallback: the report still builds when the writer produced nothing.
    result.update(report_draft={}, report_flags=["The report writer failed (stub)."])
    fallback = tmp_path / "fallback.pdf"
    build_report(result, fallback)
    assert fallback.read_bytes().startswith(b"%PDF")
