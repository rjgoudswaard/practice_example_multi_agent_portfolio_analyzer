"""The LLM agents: prompts, output schemas and the node functions that run them.

Three ways of using a model are shown, from most to least expensive:

* market analyst: a LangChain `create_agent` (a ready-made tool loop) with one
  tool and a structured final answer;
* portfolio manager and report writer: one model call with structured output
  (no tools needed);
* risk manager: one plain model call that returns text.

Anything code consumes (signals, weights) is a Pydantic model, so it is
validated before the next node sees it.
"""

from typing import Literal

import pandas as pd
from langchain.agents import create_agent as LC_create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware as LC_ModelCallLimitMiddleware
from langchain.agents.middleware import ToolCallLimitMiddleware as LC_ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy as LC_ToolStrategy
from langchain_core.messages import AIMessage as LC_AIMessage
from langchain_core.messages import HumanMessage as LC_HumanMessage
from langchain_core.messages import SystemMessage as LC_SystemMessage
from langchain_core.messages import ToolMessage as LC_ToolMessage
from langgraph.runtime import Runtime as LG_Runtime
from pydantic import BaseModel, Field

from core.llm import get_llm
from systems.state import PortfolioState, RunContext
from systems.tools import get_asset_statistics
from utils.checks import REPORT_SECTIONS, check_analyst, check_report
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


# --- Market analyst: LC_create_agent with a tool ----------------------------------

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
    return LC_create_agent(
        model=get_llm(context.model),
        tools=[get_asset_statistics],
        system_prompt=ANALYST_PROMPT.format(lookback_days=context.lookback_days),
        response_format=LC_ToolStrategy(AnalystReport),  # the final answer must be an AnalystReport
        context_schema=RunContext,                    # tools read the reporting date from here
        middleware=[
            LC_ModelCallLimitMiddleware(run_limit=5),
            LC_ToolCallLimitMiddleware(tool_name="get_asset_statistics", run_limit=2),
        ],
        name="analyst",
    )


def analyst_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    agent = build_analyst(runtime.context)
    request = f"Reporting date: {runtime.context.reporting_date}\n\nAsset statistics:\n{_stats_table(state)}"
    result = agent.invoke({"messages": [LC_HumanMessage(request)]}, context=runtime.context)

    report: AnalystReport | None = result.get("structured_response")
    if report is None:
        raise ValueError("The analyst reached its call limit without producing a report")

    # The agent's conversation stays private to this node; only the results and
    # a record of its tool calls go into the shared state. Each call is matched
    # with its result message to record whether it actually returned data.
    tool_results = {message.tool_call_id: message for message in result["messages"] if isinstance(message, LC_ToolMessage)}
    tool_calls = []
    for message in result["messages"]:
        if not isinstance(message, LC_AIMessage):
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


def portfolio_manager_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    context = runtime.context
    # LangChain concept: with_structured_output makes the model answer with an
    # Allocation object instead of prose, so code can check it.
    llm = get_llm(context.model).with_structured_output(Allocation)
    signals = pd.DataFrame(state["signals"]).to_csv(index=False)
    allocation: Allocation = llm.invoke(
        [
            LC_SystemMessage(PORTFOLIO_MANAGER_PROMPT.format(constraints=_constraints_text(context.constraints))),
            LC_HumanMessage(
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


def risk_manager_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    context = runtime.context
    held = {asset: round(weight, 4) for asset, weight in state["final_weights"].items() if weight > 0}
    exposures = {name: round(value, 4) for name, value in state["exposures"].items()}
    reply = get_llm(context.model).invoke(
        [
            LC_SystemMessage(RISK_MANAGER_PROMPT),
            LC_HumanMessage(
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


# --- Report writer: one call with structured output ------------------------------

Source = Literal["statistics", "analyst", "portfolio_manager", "risk_review", "risk_manager", "controls"]


class KeyMessage(BaseModel):
    text: str = Field(description="One or two sentences.")
    sources: list[Source] = Field(description="The parts of the results this message rests on.")


class SectionCommentary(BaseModel):
    section: Literal["process", "statistics", "analyst", "portfolio_manager", "risk_review", "risk_manager", "controls"]
    text: str = Field(description="Two to four sentences on what this part of the report shows for this date.")


class ReportDraft(BaseModel):
    headline: str = Field(description="One sentence: the main conclusion for this date.")
    key_messages: list[KeyMessage] = Field(description="Three to five key messages for the committee.")
    positioning: str = Field(description="Three to five sentences: the final positioning and the reasons for it.")
    main_risks: list[str] = Field(description="Two to four main risks left in the portfolio, one sentence each.")
    watch_points: list[str] = Field(description="One to three things the committee should review or monitor.")
    sections: list[SectionCommentary] = Field(description="Exactly one commentary for each section.")


REPORT_WRITER_PROMPT = """You are the report writer of a central bank's reserve management team.
You write the investment report for the investment committee from the outputs of the other
agents and of the deterministic checks. You take no decisions and change no figures.
Rules:
- Use only the information in the briefing. Do not invent facts, causes or numbers.
- When you quote a percentage, copy it exactly as it appears in the briefing.
- Write for a committee: clear, neutral and concise. No headings or bullet characters in your texts.
- If the portfolio is not approved, or there are review flags, say so plainly.
- The sections are: process (how the workflow ran), statistics, analyst, portfolio_manager,
  risk_review, risk_manager, controls (approval and consistency checks)."""


def _by_group(state: PortfolioState, weights: dict[str, float], column: str) -> str:
    totals: dict[str, float] = {}
    for row in state["asset_stats"]:
        totals[row[column]] = totals.get(row[column], 0.0) + weights.get(row["asset_id"], 0.0)
    return ", ".join(f"{group} {value:.1%}" for group, value in sorted(totals.items()) if value > 0)


def _writer_briefing(state: PortfolioState, context: RunContext) -> str:
    """Everything the writer may use, assembled by code from the state (numbers pre-formatted)."""
    stats = pd.DataFrame(state["asset_stats"]).set_index("asset_id")
    signals = pd.DataFrame(state.get("signals") or [], columns=["asset_id", "signal"]).set_index("asset_id")
    table = stats[["asset_class", "jurisdiction"]].join(signals)
    table["return"] = stats["mean_return"].map(lambda v: f"{v:.1%}")
    table["volatility"] = stats["volatility"].map(lambda v: f"{v:.1%}")
    limits = {cap["name"]: cap["max"] for cap in context.constraints["group_caps"]}
    exposures = "; ".join(
        f"{name} {value:.1%} (limit {limits[name]:.1%})" for name, value in state["exposures"].items()
    )
    held = ", ".join(
        f"{asset} {weight:.1%}" for asset, weight in sorted(state["final_weights"].items(), key=lambda x: -x[1])
        if weight > 0
    )
    tool_calls = state.get("analyst_tool_calls") or []
    return "\n".join(
        [
            f"Reporting date: {context.reporting_date}",
            f"Status: {'APPROVED' if state['approved'] else 'NOT APPROVED'}; "
            f"breaches still open: {'; '.join(state['breaches']) or 'none'}",
            "Workflow path: " + " -> ".join(entry["node"] for entry in state.get("trace") or []),
            "",
            f"[statistics] Per asset over the last {context.lookback_days} trading days, with the analyst's signal:",
            table.to_csv(),
            "[analyst] Summary: " + state.get("analyst_summary", ""),
            f"[analyst] Tool calls: {len(tool_calls)} ({sum(1 for c in tool_calls if c.get('ok'))} returned data)",
            "",
            "[portfolio_manager] Rationale: " + state.get("pm_rationale", ""),
            "[portfolio_manager] Proposed weights by asset class: "
            + _by_group(state, state["proposed_weights"], "asset_class"),
            "",
            "[risk_review] Adjustments: " + ("; ".join(state.get("risk_adjustments") or []) or "none"),
            "[risk_review] Final exposure per limit: " + exposures,
            "Final weights by asset class: " + _by_group(state, state["final_weights"], "asset_class"),
            "Final weights by jurisdiction: " + _by_group(state, state["final_weights"], "jurisdiction"),
            "Final weights per asset: " + held,
            "",
            "[risk_manager] Commentary: " + state.get("risk_commentary", ""),
            "",
            "[controls] Analyst consistency flags: " + ("; ".join(state.get("analyst_flags") or []) or "none"),
        ]
    )


def report_writer_node(state: PortfolioState, runtime: LG_Runtime[RunContext]) -> dict:
    """Write the report's prose. Unlike the other agents, a failure here does not stop the run.

    The weights do not depend on this node, so if the model fails twice the
    report falls back to the agents' own texts and a flag says so. That is why
    the retry is written out here instead of using the graph's retry policy
    (which would fail the whole date after the last attempt).
    """
    context = runtime.context
    llm = get_llm(context.model).with_structured_output(ReportDraft)
    messages = [LC_SystemMessage(REPORT_WRITER_PROMPT), LC_HumanMessage(_writer_briefing(state, context))]
    last_error = None
    for _ in range(2):
        try:
            draft: ReportDraft = llm.invoke(messages, config={"run_name": "report_writer_llm"})
            break
        except Exception as error:  # invalid structured output, CLI error, ...
            last_error = error
    else:
        return {"report_draft": {}, "report_flags": [
            f"The report writer failed ({last_error}); the report shows the agents' own texts only."
        ]}

    draft_dict = draft.model_dump()
    # Keep one commentary per section, in report order (a duplicate is dropped, a missing one is flagged).
    by_section = {item["section"]: item for item in reversed(draft_dict["sections"])}
    draft_dict["sections"] = [by_section[s] for s in REPORT_SECTIONS if s in by_section]
    return {"report_draft": draft_dict, "report_flags": check_report(draft_dict, state, context.constraints)}
