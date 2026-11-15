"""Charts and the workflow diagram, shared by the notebook and the PDF report.

Every chart function takes the workflow state (`result`) and returns a
matplotlib `Figure`. The notebook shows it with `display(fig)`; the report saves
it as a PNG. Figures are built with `Figure(...)` instead of `pyplot`, so no
global plotting state is touched and the functions work in any environment.
"""

from collections import Counter

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import PercentFormatter

from utils.data import read_assets, read_assets_metadata
from utils.portfolio import group_exposures

CLASS_COLOURS = {"government_bond": "#4C72B0", "corporate_bond": "#DD8452", "equity": "#C44E52", "cash": "#8C8C8C"}
SIGNAL_COLOURS = {"high": "#55A868", "neutral": "#BBBBBB", "low": "#C44E52", "missing": "#000000"}
STYLE = {"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False}

# --- Tables derived from the state ---------------------------------------------


def stats_frame(result: dict) -> pd.DataFrame:
    """Per-asset statistics and metadata, indexed by asset_id."""
    return pd.DataFrame(result["asset_stats"]).set_index("asset_id")


def signals_frame(result: dict) -> pd.DataFrame:
    """Statistics joined with the analyst's signals; assets without a signal get 'missing'."""
    signals = pd.DataFrame(result.get("signals") or [], columns=["asset_id", "signal", "rationale"])
    frame = stats_frame(result)[["asset_class", "sharpe_like"]].join(signals.set_index("asset_id"))
    frame["signal"] = frame["signal"].fillna("missing")
    frame["rationale"] = frame["rationale"].fillna("")
    return frame


def weights_frame(result: dict) -> pd.DataFrame:
    """Proposed vs final weight of every asset held in either, largest final weight first."""
    weights = pd.DataFrame({"proposed": result["proposed_weights"], "final": result["final_weights"]})
    weights["change"] = weights["final"] - weights["proposed"]
    weights = stats_frame(result)[["asset_class", "jurisdiction"]].join(weights)
    held = (weights["proposed"] > 0) | (weights["final"] > 0)
    return weights[held].sort_values("final", ascending=False)


def exposures_frame(result: dict, constraints: dict) -> pd.DataFrame:
    """Exposure per constrained group: in the proposal, in the final weights, and the limit."""
    return pd.DataFrame(
        {
            "proposed": group_exposures(result["proposed_weights"], read_assets_metadata(), constraints),
            "final": result["exposures"],
            "limit": {cap["name"]: cap["max"] for cap in constraints["group_caps"]},
        }
    )


# --- Charts ----------------------------------------------------------------------


@matplotlib.rc_context(STYLE)
def risk_return_chart(result: dict) -> Figure:
    """Scatter of volatility vs mean return per asset, coloured by asset class."""
    stats = stats_frame(result)
    fig = Figure(figsize=(7, 3.6), layout="constrained")
    ax = fig.add_subplot()
    for asset_class, group in stats.groupby("asset_class"):
        ax.scatter(group["volatility"], group["mean_return"], s=30, label=asset_class, color=CLASS_COLOURS.get(asset_class))
    for asset_id, row in stats.iterrows():
        ax.annotate(asset_id, (row["volatility"], row["mean_return"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(xlabel="Volatility (annualised)", ylabel="Mean return (annualised)", title="Risk and return per asset")
    ax.legend()
    return fig


@matplotlib.rc_context(STYLE)
def signal_chart(result: dict) -> Figure:
    """Sharpe-like score per asset, coloured by the analyst's signal."""
    ordered = signals_frame(result).sort_values("sharpe_like")
    fig = Figure(figsize=(7, 4.6), layout="constrained")
    ax = fig.add_subplot()
    ax.barh(ordered.index, ordered["sharpe_like"], color=ordered["signal"].map(SIGNAL_COLOURS))
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.tick_params(axis="y", labelsize=6.5)
    used = [signal for signal in SIGNAL_COLOURS if signal in set(ordered["signal"])]
    ax.legend([Patch(color=SIGNAL_COLOURS[s]) for s in used], used, title="Analyst signal")
    ax.set(xlabel="Sharpe-like score", title="Does the analyst's signal follow the numbers?")
    return fig


@matplotlib.rc_context(STYLE)
def allocation_chart(result: dict, weights: dict[str, float], title: str) -> Figure:
    """Bar per asset held plus a pie per asset class."""
    stats = stats_frame(result)
    weights = pd.Series(weights)
    held = weights[weights > 0].sort_values()
    by_class = weights.groupby(stats["asset_class"]).sum()
    by_class = by_class[by_class > 0]

    fig = Figure(figsize=(7, 3.2), layout="constrained")
    ax_assets, ax_classes = fig.subplots(1, 2, width_ratios=[1.6, 1])
    ax_assets.barh(held.index, held, color=stats.loc[held.index, "asset_class"].map(CLASS_COLOURS))
    ax_assets.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax_assets.tick_params(axis="y", labelsize=6.5)
    ax_assets.set(title=f"{title}: per asset held")
    ax_classes.pie(
        by_class, labels=by_class.index, colors=[CLASS_COLOURS.get(c) for c in by_class.index],
        autopct="%1.0f%%", textprops={"fontsize": 7},
    )
    ax_classes.set(title="per asset class")
    return fig


@matplotlib.rc_context(STYLE)
def exposure_chart(result: dict, constraints: dict) -> Figure:
    """Exposure per constrained group, proposal vs final, with the limit as a red line."""
    exposures = exposures_frame(result, constraints)
    fig = Figure(figsize=(7, 3), layout="constrained")
    ax = fig.add_subplot()
    positions = range(len(exposures))
    ax.bar([p - 0.2 for p in positions], exposures["proposed"], width=0.4, color="#BBBBBB", label="proposed")
    ax.bar([p + 0.2 for p in positions], exposures["final"], width=0.4, color="#4C72B0", label="final")
    for position, limit in zip(positions, exposures["limit"]):
        ax.hlines(limit, position - 0.45, position + 0.45, colors="red", linestyles="--", label="limit" if position == 0 else None)
    ax.set_xticks(list(positions), exposures.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set(title="Exposure per constrained group: proposal vs final")
    ax.legend()
    return fig


# --- Cover image ------------------------------------------------------------------------

COVER_BACKGROUND = "#0f2a47"
COVER_TINTS = {"government_bond": "#8fb4e3", "corporate_bond": "#f2b27a", "equity": "#ee8590", "cash": "#d0d4da"}


def cover_image(as_of: str, width_cm: float = 21.0, height_cm: float = 14.0) -> Figure:
    """Abstract cover: every asset's price history up to `as_of`, as glowing lines on dark blue.

    Prices are rebased to 1 and drawn on a log scale, so the asset classes fan
    out by how much they grew. The bottom of the image is darkened so white
    text placed on top of it stays readable.
    """
    prices = read_assets(as_of=as_of)
    rebased = prices / prices.iloc[0]
    asset_classes = read_assets_metadata()["asset_class"]

    fig = Figure(figsize=(width_cm / 2.54, height_cm / 2.54), facecolor=COVER_BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor(COVER_BACKGROUND)
    ax.set_axis_off()
    ax.set_yscale("log")
    for asset in rebased.columns:
        colour = COVER_TINTS.get(asset_classes.get(asset), "#ffffff")
        series = rebased[asset]
        ax.plot(series.index, series, color=colour, linewidth=3.5, alpha=0.07)   # soft glow
        ax.plot(series.index, series, color=colour, linewidth=0.8, alpha=0.75)   # the line itself
        ax.plot(series.index[-1], series.iloc[-1], "o", color=colour, markersize=2.5)  # today's level

    # Room on the right for the end dots, and empty space at the bottom for the title.
    low, high = rebased.min().min(), rebased.max().max()
    span = rebased.index[-1] - rebased.index[0]
    ax.set_xlim(rebased.index[0], rebased.index[-1] + span * 0.015)
    # Lines fill 32%-90% of the height (log scale): bottom part stays dark for the title.
    total = (high / low) ** (1 / 0.58)
    ax.set_ylim(low / total ** 0.32, high * total ** 0.10)

    # Darken the lower part: transparent at 60% height, almost solid at the bottom.
    shade = fig.add_axes((0, 0, 1, 1))
    shade.set_axis_off()
    alpha = np.clip((0.6 - np.linspace(0, 1, 256)) / 0.6, 0, 1) ** 1.5 * 0.9
    rgba = np.zeros((256, 1, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb(COVER_BACKGROUND)
    rgba[:, 0, 3] = alpha
    shade.imshow(rgba, extent=(0, 1, 0, 1), origin="lower", aspect="auto")
    return fig


# --- Workflow diagram ----------------------------------------------------------------

# Where each node is drawn: (column, row). Update this when you add a node to the
# graph; a node missing here is still drawn, in an extra row at the bottom.
DIAGRAM_LAYOUT = {
    "__start__": (0, 0),
    "statistics": (1, 0),
    "analyst": (2, 0),
    "portfolio_manager": (3, 0),
    "risk_review": (4, 0),
    "risk_manager": (5, 0),
    "report_writer": (6, 0),
    "__end__": (7, 0),
    "rebalance": (4, -1),
}
NODE_KINDS = {
    "statistics": "Python",
    "analyst": "LLM agent + tool",
    "portfolio_manager": "LLM",
    "risk_review": "Python",
    "rebalance": "Python",
    "risk_manager": "LLM",
    "report_writer": "LLM",
}
DONE = {"facecolor": "#d6e4f0", "edgecolor": "#4C72B0", "text": "#1a1a1a", "linestyle": "-"}
CURRENT = {"facecolor": "#1f4e79", "edgecolor": "#1f4e79", "text": "white", "linestyle": "-"}
UPCOMING = {"facecolor": "#f2f2f2", "edgecolor": "#BBBBBB", "text": "#999999", "linestyle": "-"}
SKIPPED = {"facecolor": "white", "edgecolor": "#BBBBBB", "text": "#999999", "linestyle": "--"}


def _node_styles(graph, trace: list[dict] | None, current: tuple[str, ...]) -> dict[str, dict]:
    """Pick a style per node from the trace: done, current, upcoming or skipped."""
    if not trace:
        return {node: DONE for node in graph.nodes}
    order = [entry["node"] for entry in trace]
    first_seen = {node: order.index(node) for node in set(order)}
    current_step = min((first_seen[node] for node in current if node in first_seen), default=len(order))
    styles = {}
    for node in graph.nodes:
        if node in current:
            styles[node] = CURRENT
        elif node == "__start__":
            styles[node] = DONE
        elif node == "__end__":
            styles[node] = DONE if not current else UPCOMING
        elif node not in first_seen:
            styles[node] = SKIPPED
        elif first_seen[node] < current_step:
            styles[node] = DONE
        else:
            styles[node] = UPCOMING
    return styles


def graph_diagram(graph, trace: list[dict] | None = None, current: tuple[str, ...] = (), compact: bool = False) -> Figure:
    """Draw the workflow graph (`workflow.get_graph()`).

    Without a trace every node is drawn plainly. With a trace, nodes that ran are
    filled, nodes that never ran are dashed, and a node that ran more than once
    gets a count. `current` highlights the nodes of one report page; nodes after
    it are greyed. `compact=True` is the small version for page headers.
    """
    styles = _node_styles(graph, trace, current)
    runs = Counter(entry["node"] for entry in trace or [])
    positions = dict(DIAGRAM_LAYOUT)
    unknown = [node for node in graph.nodes if node not in positions]
    bottom_row = min(row for _, row in positions.values()) - 1
    positions.update({node: (column + 1, bottom_row) for column, node in enumerate(unknown)})
    positions = {node: positions[node] for node in graph.nodes}

    columns = [column for column, _ in positions.values()]
    rows = [row for _, row in positions.values()]
    height = (0.8 if compact else 1.1) * (max(rows) - min(rows) + 1)
    fig = Figure(figsize=(8, height))  # narrow figure: text stays readable when scaled to page width
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(min(columns) - 0.55, max(columns) + 0.55)
    ax.set_ylim(min(rows) - 0.5, max(rows) + 0.5)

    patches = {}
    for node, (x, y) in positions.items():
        style = styles[node]
        terminal = node in ("__start__", "__end__")
        width, box_height = (0.45, 0.32) if terminal else (0.74, 0.5 if compact else 0.62)
        patch = FancyBboxPatch(
            (x - width / 2, y - box_height / 2), width, box_height,
            boxstyle="round,pad=0.01,rounding_size=0.08",
            facecolor=style["facecolor"], edgecolor=style["edgecolor"], linestyle=style["linestyle"], linewidth=1.2,
        )
        ax.add_patch(patch)
        patches[node] = patch
        label = node.strip("_") if terminal else node.replace("_", "\n")
        show_kind = not compact and node in NODE_KINDS
        ax.text(x, y + (0.07 if show_kind else 0), label, ha="center", va="center", fontsize=8 if compact else 9,
                color=style["text"], fontweight="bold" if node in current else "normal")
        if show_kind:  # inside the box, so it never collides with arrows
            ax.text(x, y - box_height / 2 + 0.07, NODE_KINDS[node], ha="center", va="center", fontsize=6.5,
                    style="italic", color=style["text"], alpha=0.8)
        if runs[node] > 1:
            ax.text(x + width / 2, y + box_height / 2, f"×{runs[node]}", ha="center", va="center", fontsize=7,
                    color="white", bbox={"boxstyle": "circle,pad=0.2", "facecolor": "#C44E52", "edgecolor": "none"})

    edge_pairs = {(edge.source, edge.target) for edge in graph.edges}
    for edge in graph.edges:
        taken = not trace or (styles[edge.source] is not SKIPPED and styles[edge.target] is not SKIPPED)
        bend = 0.25 if (edge.target, edge.source) in edge_pairs else 0.0  # two-way pair: curve both
        ax.add_patch(
            FancyArrowPatch(
                positions[edge.source], positions[edge.target], patchA=patches[edge.source], patchB=patches[edge.target],
                arrowstyle="-|>", mutation_scale=10, connectionstyle=f"arc3,rad={bend}",
                linestyle="--" if edge.conditional else "-", linewidth=1.1,
                color="#333333" if taken else "#CCCCCC",
            )
        )

    if trace and not compact:
        handles = [
            Patch(facecolor=DONE["facecolor"], edgecolor=DONE["edgecolor"], label="node ran"),
            Patch(facecolor="white", edgecolor="#BBBBBB", linestyle="--", label="node did not run"),
            Line2D([], [], color="#333333", linestyle="--", label="conditional edge (router decides)"),
        ]
        ax.legend(handles=handles, loc="lower left", fontsize=8, frameon=False)
    return fig
