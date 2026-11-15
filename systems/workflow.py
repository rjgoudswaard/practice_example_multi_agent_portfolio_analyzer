"""The workflow as an explicit LangGraph graph.

    statistics -> analyst -> portfolio_manager -> risk_review -+-> risk_manager -> report_writer -> END
     (Python)      (LLM)          (LLM)            (Python)    |       (LLM)           (LLM)
                                                      ^        v
                                                      +--- rebalance (Python)

LangGraph concepts used here:
* nodes are functions `(state, runtime) -> dict of changed keys`;
* edges fix the order; a conditional edge calls a router function that reads
  the state and returns the name of the next node;
* a retry policy re-runs a node that raised (e.g. the model returned bad output);
* a reducer on the `trace` key: every node appends an entry instead of
  overwriting, so the final state records the path the run took.
"""

import time
from collections.abc import Callable

from langgraph.graph import END as LG_END
from langgraph.graph import START as LG_START
from langgraph.graph import StateGraph as LG_StateGraph
from langgraph.runtime import Runtime as LG_Runtime
from langgraph.types import RetryPolicy as LG_RetryPolicy

from systems.agents import analyst_node, portfolio_manager_node, report_writer_node, risk_manager_node
from systems.state import PortfolioState, RunContext
from utils.data import read_assets, read_assets_metadata
from utils.metrics import asset_statistics
from utils.portfolio import check_constraints, group_exposures, rebalance

# --- Deterministic nodes -------------------------------------------------------


def statistics_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    """Compute per-asset statistics from data up to the reporting date."""
    context = runtime.context
    prices = read_assets(as_of=context.reporting_date)
    stats = asset_statistics(prices, context.lookback_days)
    table = read_assets_metadata().join(stats).reset_index()
    return {"asset_stats": table.to_dict(orient="records")}


def risk_review_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    """Check the current weights against every constraint. Changes nothing itself."""
    constraints = runtime.context.constraints
    metadata = read_assets_metadata()
    # First pass reviews the manager's proposal; after a rebalance, the rebalanced weights.
    weights = state.get("final_weights") or state["proposed_weights"]
    breaches = check_constraints(weights, metadata, constraints)
    return {
        "final_weights": weights,
        "exposures": group_exposures(weights, metadata, constraints),
        "breaches": breaches,
        "approved": not breaches,
    }


def rebalance_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    """Bring the weights back inside the limits with a fixed rule."""
    weights, adjustments = rebalance(state["final_weights"], read_assets_metadata(), runtime.context.constraints)
    return {
        "final_weights": weights,
        "risk_adjustments": adjustments,
        "rebalance_count": state.get("rebalance_count", 0) + 1,
    }


def after_risk_review(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> str:
    """Router: rebalance while there are breaches and rebalances left, otherwise go on."""
    if state["breaches"] and state.get("rebalance_count", 0) < runtime.context.max_rebalances:
        return "rebalance"
    return "risk_manager"


# --- Traceability ----------------------------------------------------------------


def traced(name: str, node: Callable) -> Callable:
    """Wrap a node so every run of it appends one entry to `state["trace"]`.

    The entry says which node ran, how long it took and which state keys it
    wrote. For the risk loop it also keeps the breaches and adjustments of that
    pass, which would otherwise be overwritten by the next pass.
    """

    def run_and_record(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
        started = time.perf_counter()
        update = node(state, runtime) or {}
        entry = {"node": name, "seconds": round(time.perf_counter() - started, 2), "wrote": sorted(update)}
        if "breaches" in update:
            entry["breaches"] = update["breaches"]
        if "risk_adjustments" in update:
            entry["adjustments"] = update["risk_adjustments"]
        flags = update.get("analyst_flags") or update.get("report_flags")
        if flags:
            entry["flags"] = len(flags)
        return {**update, "trace": [entry]}  # a one-item list: the reducer appends it

    return run_and_record


# --- Graph ---------------------------------------------------------------------


def build_workflow():
    graph = LG_StateGraph(PortfolioState, context_schema=RunContext)

    llm_retry = LG_RetryPolicy(max_attempts=2)  # one retry if a model call fails or returns invalid output

    graph.add_node("statistics", traced("statistics", statistics_node))
    graph.add_node("analyst", traced("analyst", analyst_node), retry_policy=llm_retry)
    graph.add_node("portfolio_manager", traced("portfolio_manager", portfolio_manager_node), retry_policy=llm_retry)
    graph.add_node("risk_review", traced("risk_review", risk_review_node))
    graph.add_node("rebalance", traced("rebalance", rebalance_node))
    graph.add_node("risk_manager", traced("risk_manager", risk_manager_node), retry_policy=llm_retry)
    # No retry policy: the writer retries itself and falls back gracefully (see report_writer_node).
    graph.add_node("report_writer", traced("report_writer", report_writer_node))

    graph.add_edge(LG_START, "statistics")
    graph.add_edge("statistics", "analyst")
    graph.add_edge("analyst", "portfolio_manager")
    graph.add_edge("portfolio_manager", "risk_review")
    graph.add_conditional_edges("risk_review", after_risk_review, ["rebalance", "risk_manager"])
    graph.add_edge("rebalance", "risk_review")
    graph.add_edge("risk_manager", "report_writer")
    graph.add_edge("report_writer", LG_END)

    return graph.compile(name="markets_workflow")
