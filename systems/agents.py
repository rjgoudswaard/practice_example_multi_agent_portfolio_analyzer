"""The LLM agents: prompts, output schemas and the node functions that run them.

Three ways of using a model are shown, from most to least expensive:

* market analyst: a LangChain `create_agent` (a ready-made tool loop) with one
  tool and a structured final answer;
* portfolio manager: one model call with structured output (no tools needed);
* risk manager: one plain model call that returns text.

Anything code consumes (signals, weights) is a Pydantic model, so it is
validated before the next node sees it.
"""

from typing import Literal

import pandas as pd
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from core.llm import get_llm
from systems.state import PortfolioState, RunContext
from systems.tools import get_asset_statistics
from utils.checks import check_analyst
from utils.portfolio import normalise_weights

# --- Output schemas ----------------------------------------------------------


class AssetSignal(BaseModel):
    asset_id: str
    signal: Literal["high", "neutral", "low"] = Field(description="Attractiveness of the asset.")
    rationale: str = Field(description="One sentence citing the statistics behind the signal.")


class AnalystReport(BaseModel):
    summary: str = Field(description="Three to five sentences on what the statistics show across asset classes.")
    signals: list[AssetSignal] = Field(description="Exactly one signal per asset in the universe.")


class AssetWeight(BaseModel):
    asset_id: str
    weight: float = Field(ge=0, le=1, description="Portfolio share between 0 and 1.")


class Allocation(BaseModel):
    weights: list[AssetWeight] = Field(description="Weights of the assets held. They must sum to 1.")
    rationale: str = Field(description="Three to five sentences explaining the allocation.")


# --- Prompt helpers ----------------------------------------------------------


def _stats_table(state: PortfolioState) -> str:
    return pd.DataFrame(state["asset_stats"]).to_csv(index=False)


def _constraints_text(constraints: dict) -> str:
    lines = ["- No short selling: every weight is 0 or more."] if constraints.get("long_only") else []
    lines += [f"- {cap['name']}: at most {cap['max']:.0%} of the portfolio." for cap in constraints["group_caps"]]
    return "\n".join(lines)


# --- Market analyst: create_agent with a tool ----------------------------------

ANALYST_PROMPT = """You are the market analyst of a central bank's reserve management team.
You judge how attractive each asset in the investment universe is, using only the
statistics you are given or fetch with your tool. You get statistics for the last
{lookback_days} trading days. First call get_asset_statistics once with a shorter
window to see whether recent behaviour differs. Only after you have that result,
submit your report by calling the AnalystReport tool.
Rate each asset high, neutral or low and say which numbers support the rating.
Reserve managers put safety and liquidity before return."""


def build_analyst(context: RunContext):
    """Create the analyst agent.

    LangChain concept: `create_agent` returns a small LangGraph graph that loops
    model -> tools -> model until the model stops asking for tools. Middleware
    caps the loop so a confused model cannot burn tokens forever.
    """
    return create_agent(
        model=get_llm(context.model),
        tools=[get_asset_statistics],
        system_prompt=ANALYST_PROMPT.format(lookback_days=context.lookback_days),
        response_format=ToolStrategy(AnalystReport),  # the final answer must be an AnalystReport
        context_schema=RunContext,                    # tools read the reporting date from here
        middleware=[
            ModelCallLimitMiddleware(run_limit=5),
            ToolCallLimitMiddleware(tool_name="get_asset_statistics", run_limit=2),
        ],
        name="analyst",
    )


def analyst_node(state: PortfolioState, runtime: Runtime[RunContext]) -> dict:
    agent = build_analyst(runtime.context)
    request = f"Reporting date: {runtime.context.reporting_date}\n\nAsset statistics:\n{_stats_table(state)}"
    result = agent.invoke({"messages": [HumanMessage(request)]}, context=runtime.context)

    report: AnalystReport | None = result.get("structured_response")
    if report is None:
        raise ValueError("The analyst reached its call limit without producing a report")

    # The agent's conversation stays private to this node; only the results and
    # a record of its tool calls go into the shared state. Each call is matched
    # with its result message to record whether it actually returned data.
    tool_results = {message.tool_call_id: message for message in result["messages"] if isinstance(message, ToolMessage)}
    tool_calls = []
    for message in result["messages"]:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["name"] != get_asset_statistics.name:
                continue
            reply = tool_results.get(call["id"])
            ok = reply is not None and reply.status != "error" and not str(reply.content).startswith("Error")
            tool_calls.append({"tool": call["name"], "arguments": call["args"], "ok": ok})

    signals = [signal.model_dump() for signal in report.signals]
    # Deterministic check: does what the analyst says match what it actually did?
    flags = check_analyst(
        summary=report.summary,
        signals=signals,
        tool_calls=tool_calls,
        universe=[row["asset_id"] for row in state["asset_stats"]],
        lookback_days=runtime.context.lookback_days,
    )
    return {
        "analyst_summary": report.summary,
        "signals": signals,
        "analyst_tool_calls": tool_calls,
        "analyst_flags": flags,
    }


# --- Portfolio manager: one call with structured output ------------------------

PORTFOLIO_MANAGER_PROMPT = """You are the portfolio manager of a central bank's reserve management team.
Propose portfolio weights for the investment universe from the analyst's signals
and the asset statistics. Safety and liquidity come before return, and the
portfolio should be diversified.
The portfolio must respect these constraints:
{constraints}
Use only asset ids from the statistics table. The weights must sum to 1."""


def portfolio_manager_node(state: PortfolioState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    # LangChain concept: with_structured_output makes the model answer with an
    # Allocation object instead of prose, so code can check it.
    llm = get_llm(context.model).with_structured_output(Allocation)
    signals = pd.DataFrame(state["signals"]).to_csv(index=False)
    allocation: Allocation = llm.invoke(
        [
            SystemMessage(PORTFOLIO_MANAGER_PROMPT.format(constraints=_constraints_text(context.constraints))),
            HumanMessage(
                f"Reporting date: {context.reporting_date}\n\n"
                f"Analyst summary:\n{state['analyst_summary']}\n\n"
                f"Analyst signals:\n{signals}\n"
                f"Asset statistics:\n{_stats_table(state)}"
            ),
        ],
        config={"run_name": "portfolio_manager_llm"},
    )
    # Deterministic clean-up: known assets only, no negatives, sum exactly 1.
    universe = [row["asset_id"] for row in state["asset_stats"]]
    proposed = normalise_weights({item.asset_id: item.weight for item in allocation.weights}, universe)
    return {"proposed_weights": proposed, "pm_rationale": allocation.rationale}


# --- Risk manager: one plain call ----------------------------------------------

RISK_MANAGER_PROMPT = """You are the risk manager of a central bank's reserve management team.
Explain the final portfolio to the investment committee in at most 150 words of
plain prose: its main exposures, how it sits against each limit, what the risk
review changed and why, and the main risk left in the portfolio.
Use only the numbers you are given. If constraints are still breached, say so
clearly and state that the portfolio is not approved."""


def risk_manager_node(state: PortfolioState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    held = {asset: round(weight, 4) for asset, weight in state["final_weights"].items() if weight > 0}
    exposures = {name: round(value, 4) for name, value in state["exposures"].items()}
    reply = get_llm(context.model).invoke(
        [
            SystemMessage(RISK_MANAGER_PROMPT),
            HumanMessage(
                f"Reporting date: {context.reporting_date}\n"
                f"Limits:\n{_constraints_text(context.constraints)}\n\n"
                f"Final weights: {held}\n"
                f"Exposure per limit: {exposures}\n"
                f"Adjustments made by the risk review: {state.get('risk_adjustments') or 'none'}\n"
                f"Constraints still breached: {state['breaches'] or 'none'}\n\n"
                f"Asset statistics:\n{_stats_table(state)}"
            ),
        ],
        config={"run_name": "risk_manager_llm"},
    )
    return {"risk_commentary": reply.content}
