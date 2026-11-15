"""Shared state and runtime context of the workflow.

LangGraph concept: the *state* is one dictionary that all nodes share. A node
returns only the keys it changed and LangGraph merges them in. Keys must be
declared here: a key a node returns that is not declared is dropped silently.

The *runtime context* is the opposite: fixed for the whole run, set by our code
at invoke time, readable by nodes and tools but not changeable by them (and not
by the model). The reporting date lives there, which is how look-ahead is
prevented: tools take the date from the context, never from the model.
"""

import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict


@dataclass(frozen=True)
class RunContext:
    """Fixed parameters of one reporting-date run."""

    reporting_date: str
    model: str
    lookback_days: int
    constraints: dict
    max_rebalances: int


class PortfolioState(TypedDict, total=False):
    """What the nodes pass to each other. Each key is written by one node."""

    # statistics node (Python)
    asset_stats: list[dict]        # per asset: metadata + mean_return, volatility, sharpe_like

    # analyst node (LLM agent with a tool)
    analyst_summary: str
    signals: list[dict]            # per asset: asset_id, signal (high/neutral/low), rationale
    analyst_tool_calls: list[dict] # which tool calls the analyst made and whether each returned data
    analyst_flags: list[str]       # where the analyst's text contradicts its trace (empty = none found)

    # portfolio_manager node (LLM, structured output)
    proposed_weights: dict[str, float]
    pm_rationale: str

    # risk_review and rebalance nodes (Python)
    final_weights: dict[str, float]
    exposures: dict[str, float]    # summed weight per capped group
    breaches: list[str]            # constraints still breached (empty = compliant)
    risk_adjustments: list[str]    # what the rebalance changed
    rebalance_count: int
    approved: bool                 # True only if final_weights meet every constraint

    # risk_manager node (LLM, plain text)
    risk_commentary: str

    # report_writer node (LLM, structured output)
    report_draft: dict             # headline, key messages, positioning, risks, watch points, per-section texts
    report_flags: list[str]        # figures the writer quoted that match nothing in the results, etc.

    # every node (added by the `traced` wrapper in workflow.py)
    # LangGraph concept: a *reducer*. Normally a returned value replaces the old
    # one. With `Annotated[list, operator.add]`, LangGraph combines old and new
    # with `old + new`, so each node's entry is appended and the list records
    # the path the run took (including how often the risk loop ran).
    trace: Annotated[list[dict], operator.add]  # per node run: node, seconds, keys written, ...
