"""Test the graph wiring with the LLM nodes replaced by stubs (no model calls)."""

import config
import systems.workflow as workflow_module
from systems.state import RunContext
from utils.data import read_assets_metadata
from utils.portfolio import check_constraints, normalise_weights


def test_breaching_proposal_is_rebalanced_and_approved(monkeypatch):
    universe = list(read_assets_metadata().index)

    def fake_analyst(state, runtime):
        return {"analyst_summary": "stub", "signals": []}

    def fake_portfolio_manager(state, runtime):
        # Everything in US technology equities: breaches the equity and the US cap.
        return {"proposed_weights": normalise_weights({"US_EQUITY_TECH": 1.0}, universe), "pm_rationale": "stub"}

    def fake_risk_manager(state, runtime):
        return {"risk_commentary": "stub"}

    monkeypatch.setattr(workflow_module, "analyst_node", fake_analyst)
    monkeypatch.setattr(workflow_module, "portfolio_manager_node", fake_portfolio_manager)
    monkeypatch.setattr(workflow_module, "risk_manager_node", fake_risk_manager)

    context = RunContext(
        reporting_date="2025-10-31",
        model="unused",
        lookback_days=config.LOOKBACK_DAYS,
        constraints=config.CONSTRAINTS,
        max_rebalances=1,
    )
    result = workflow_module.build_workflow().invoke({}, context=context)

    assert result["rebalance_count"] == 1
    assert result["risk_adjustments"]
    assert result["approved"] is True
    assert check_constraints(result["final_weights"], read_assets_metadata(), config.CONSTRAINTS) == []
