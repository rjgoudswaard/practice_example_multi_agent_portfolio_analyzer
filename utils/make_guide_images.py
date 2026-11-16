"""Draw the images for the LangGraph/LangChain guide in docs/langgraph_langchain.md.

Run:  python -m utils.make_guide_images   (writes the PNGs to docs/img/)

No model calls and no data are needed. The text of the guide lives in the
Markdown file; this script only draws the pictures, so they follow the code:
- workflow.png is the same figure the reports use (`charts.graph_diagram`);
- kind_<kind>.png shows each way of building a node in general;
- node_<name>.png shows, per node in the graph, which kind it is (top strip)
  and the steps inside it (below);
- pattern_<name>.png shows a pattern between nodes (who picks the next node).

When you add a node to the graph, add its steps to NODE_DIAGRAMS below and a
section to the guide; tests/test_guide.py checks that both exist.
"""

from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon

import config
from systems.workflow import build_workflow
from utils import charts

DOCS_DIR = config.ROOT / "docs"
IMAGE_DIR = DOCS_DIR / "img"
GUIDE_FILE = DOCS_DIR / "langgraph_langchain.md"

# --- Kinds of node and roles of steps -----------------------------------------------

# Three behaviours (who decides inside the node), then a way of combining them.
KINDS = {
    "python": "Code only\n(no model)",
    "llm_call": "Single model call",
    "agent": "Prebuilt agent loop\n(create_agent)",
    "subgraph": "Custom subgraph\n(combines these)",
}

# Colour per role of a step: (fill, border).
ROLES = {
    "state": ("#f2f2f2", "#888888"),
    "code": ("#d6e4f0", "#4C72B0"),
    "llm": ("#fde2cc", "#DD8452"),
    "tool": ("#dcefdc", "#55A868"),
    "schema": ("#ece2f0", "#8172B3"),
    "human": ("#fff2cc", "#bf9000"),
}
ROLE_LABELS = {
    "state": "shared state / context",
    "code": "deterministic Python",
    "llm": "model call",
    "tool": "tool (model asks, code runs)",
    "schema": "Pydantic schema (validated)",
    "human": "human decision",
}

# --- Diagrams inside a node -----------------------------------------------------------
# A diagram is: kind, steps on the main row as (label, role), optionally a tool box
# above one step {index: (label, role, note)} and dashed arrows back along the
# bottom [(from_index, to_index, label)].

NODE_DIAGRAMS = {
    "statistics": {
        "kind": "python",
        "steps": [("run context\n(date, lookback)", "state"), ("read_assets\n(as_of=date)", "code"),
                  ("asset_statistics\n()", "code"), ("join asset\nmetadata", "code"), ("asset_stats\n→ state", "state")],
    },
    "analyst": {
        "kind": "agent",
        "steps": [("asset_stats\nfrom state", "state"), ("prompt +\nstats table", "code"), ("model\n(get_llm)", "llm"),
                  ("AnalystReport\n(validated)", "schema"), ("check_analyst\n(consistency)", "code"),
                  ("signals, summary,\nflags → state", "state")],
        "above": {2: ("get_asset_\nstatistics or\nAnalystReport", "tool",
                      "the final answer is also a tool call:\nloop ends when the model submits\na valid AnalystReport (a schema\nerror gives it another round);\nmax 5 model calls, 2 statistics calls")},
    },
    "portfolio_manager": {
        "kind": "llm_call",
        "steps": [("signals, stats,\nconstraints", "state"), ("prompt", "code"), ("model\n× 1", "llm"),
                  ("Allocation\n(Pydantic)", "schema"), ("normalise_\nweights", "code"),
                  ("proposed_weights\n→ state", "state")],
    },
    "risk_review": {
        "kind": "python",
        "steps": [("proposed or\nfinal weights", "state"), ("check_\nconstraints", "code"), ("group_\nexposures", "code"),
                  ("breaches,\napproved → state", "state")],
    },
    "rebalance": {
        "kind": "python",
        "steps": [("final_weights\n+ constraints", "state"), ("rebalance():\nscale to caps", "code"),
                  ("move freed\nweight", "code"), ("weights, count\n→ state", "state")],
    },
    "risk_manager": {
        "kind": "llm_call",
        "steps": [("weights, exposures,\nadjustments", "state"), ("prompt", "code"), ("model\n× 1", "llm"),
                  ("risk_commentary\n(text) → state", "state")],
    },
    "report_writer": {
        "kind": "llm_call",
        "steps": [("whole state", "state"), ("_writer_briefing\n(code formats)", "code"),
                  ("model × 1\n(2 tries)", "llm"), ("ReportDraft\n(Pydantic)", "schema"),
                  ("check_report\n(percentages)", "code"), ("report_draft,\nflags → state", "state")],
    },
}

KIND_DIAGRAMS = {
    "python": {"steps": [("state in", "state"), ("Python\nfunction", "code"), ("state out", "state")]},
    "llm_call": {"steps": [("state in", "state"), ("prompt\n(code)", "code"), ("model\n× 1", "llm"),
                           ("schema", "schema"), ("check\n(code)", "code"), ("state out", "state")]},
    "agent": {"steps": [("state in", "state"), ("prompt\n(code)", "code"), ("model", "llm"), ("schema", "schema"),
                        ("check\n(code)", "code"), ("state out", "state")],
              "above": {2: ("tools +\nfinal-answer\ntool", "tool", "the model decides which tool,\nhow often and when to answer")}},
    "subgraph": {"steps": [("state in", "state"), ("fixed step\n(code)", "code"), ("model", "llm"),
                           ("check\n(code)", "code"), ("model", "llm"), ("state out", "state")],
                 "above": {2: ("tools", "tool", "")}, "back": [(3, 2, "code decides: again?")]},
}

# Not in the graph yet: what a custom subgraph node could look like.
EXAMPLE_DIAGRAMS = {
    "news_analyst": {
        "kind": "subgraph",
        "steps": [("reporting date\nfrom context", "state"), ("fetch latest\nheadlines (fixed)", "code"),
                  ("model:\npick searches", "llm"), ("code check:\nfresh, relevant?", "code"),
                  ("model: write\nassessment", "llm"), ("NewsReport\n(Pydantic)", "schema"), ("→ state", "state")],
        "above": {2: ("search_news", "tool", "model chooses\nsearch terms")},
        "back": [(3, 2, "evidence too thin → search again (max 2×)")],
    },
}

# --- Diagrams between nodes -------------------------------------------------------------
# nodes: {key: (x, y, label, role)}; a role ending in "_router" is drawn as a diamond
# (a routing function on an edge, not a node). edges: (from, to, dashed, label) with an
# optional 5th item, the arc radius (positive bends left of the direction of travel).
# notes: free text (x, y, text).

PATTERN_DIAGRAMS = {
    "code_router": {
        "nodes": {"a": (0, 0, "risk_review", "code"), "r": (1.5, 0, "router\n(Python)", "code_router"),
                  "b": (3, 0.75, "rebalance", "code"), "c": (3, -0.75, "risk_manager", "llm")},
        "edges": [("a", "r", False, ""), ("r", "b", True, "breach"), ("r", "c", True, "no breach"),
                  ("b", "a", False, "check again", 0.4)],
    },
    "supervisor": {
        "nodes": {"s": (0, 0, "supervisor\n(model)", "llm"), "m": (2.4, 1.1, "market\nanalyst", "llm"),
                  "n": (2.4, 0, "macro\nanalyst", "llm"), "w": (2.4, -1.1, "news\nanalyst", "llm"),
                  "p": (-1.9, 0, "portfolio_\nmanager", "llm")},
        "edges": [("s", "m", True, ""), ("s", "n", True, ""), ("s", "w", True, ""),
                  ("m", "s", False, ""), ("n", "s", False, ""), ("w", "s", False, ""), ("s", "p", True, "done")],
        "notes": [(0.25, -1.45, "dashed: the model picks the next agent\nsolid: the agent reports back")],
    },
    "parallel": {
        "nodes": {"a": (0, 0, "statistics", "code"), "m": (1.6, 1, "market\nanalyst", "llm"),
                  "n": (1.6, 0, "macro\nanalyst", "llm"), "w": (1.6, -1, "news\nanalyst", "llm"),
                  "j": (3.2, 0, "merge\n(code)", "code"), "p": (4.8, 0, "portfolio_\nmanager", "llm")},
        "edges": [("a", "m", False, ""), ("a", "n", False, ""), ("a", "w", False, ""), ("m", "j", False, ""),
                  ("n", "j", False, ""), ("w", "j", False, ""), ("j", "p", False, "")],
    },
    "debate": {
        "nodes": {"p": (0, 0, "portfolio_\nmanager", "llm"), "c": (1.6, 0, "critic\n(model)", "llm"),
                  "r": (3.1, 0, "judge\n(code)", "code_router"), "n": (4.6, 0, "risk_review", "code")},
        "edges": [("p", "c", False, "proposal"), ("c", "r", False, "objections"), ("r", "n", True, "accept"),
                  ("r", "p", True, "revise (max 2 rounds)", -0.3)],
    },
    "human": {
        "nodes": {"a": (0, 0, "risk_review", "code"), "r": (1.5, 0, "router\n(Python)", "code_router"),
                  "h": (3, 0.8, "human approval\n(interrupt)", "human"), "c": (4.5, 0, "risk_manager", "llm")},
        "edges": [("a", "r", False, ""), ("r", "h", True, "flags or\nbreach"), ("r", "c", True, "all clear"),
                  ("h", "c", False, "approve / edit")],
    },
}

# --- Drawing ------------------------------------------------------------------------

FIG_WIDTH = 8           # inches
MIN_COLUMNS = 7         # fixed scale, so boxes have the same size in every diagram
BOX_WIDTH, BOX_HEIGHT = 0.86, 0.6
STRIP_HEIGHT = 0.6      # inches


def _box(ax, x: float, y: float, label: str, role: str, width: float = BOX_WIDTH, height: float = BOX_HEIGHT):
    """A rounded box, or a diamond for a router; returns the patch (arrows clip to it)."""
    if role.endswith("_router"):
        fill, border = ROLES[role.removesuffix("_router")]
        w, h = width / 2 + 0.08, height / 2 + 0.12
        patch = Polygon([(x - w, y), (x, y + h), (x + w, y), (x, y - h)], closed=True,
                        facecolor=fill, edgecolor=border, linewidth=1.2)
    else:
        fill, border = ROLES[role]
        patch = FancyBboxPatch((x - width / 2, y - height / 2), width, height,
                               boxstyle="round,pad=0.01,rounding_size=0.06",
                               facecolor=fill, edgecolor=border, linewidth=1.2)
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center", fontsize=7)
    return patch


def _arrow(ax, a, b, pa=None, pb=None, rad=0.0, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, patchA=pa, patchB=pb, arrowstyle="-|>", mutation_scale=9,
                                 connectionstyle=f"arc3,rad={rad}", linewidth=1.0, color="#333333",
                                 linestyle="--" if dashed else "-"))


def _legend(ax, roles: set[str]) -> None:
    roles = {role.removesuffix("_router") for role in roles}
    handles = [Patch(facecolor=ROLES[r][0], edgecolor=ROLES[r][1], label=ROLE_LABELS[r]) for r in ROLES if r in roles]
    ax.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=6.5, frameon=False,
              bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.0)


def _draw_strip(ax, active: str | None) -> None:
    """Three behaviours, a divider, then the custom subgraph; the active kind is filled."""
    ax.set_axis_off()
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylim(-0.5, 0.5)
    for x, (kind, label) in enumerate(KINDS.items()):
        x = x + (0.1 if kind == "subgraph" else 0)
        on = kind == active
        ax.add_patch(FancyBboxPatch(
            (x - 0.46, -0.36), 0.92, 0.72, boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor="#1f4e79" if on else "white", edgecolor="#1f4e79" if on else "#BBBBBB",
            linestyle="-" if on else "--", linewidth=1.2,
        ))
        ax.text(x, 0, ("✓ " if on else "") + label, ha="center", va="center", fontsize=8,
                color="white" if on else "#999999", fontweight="bold" if on else "normal")
    ax.plot([2.55, 2.55], [-0.45, 0.45], color="#888888", linewidth=1.2)  # behaviours | combination


def _flow_extent(steps, above, back) -> tuple[float, float, int]:
    """y range and number of columns of a flow diagram, in data units."""
    columns = max(len(steps), MIN_COLUMNS)
    dips = [BOX_HEIGHT / 2 + 0.3 * abs(src - dst) for src, dst, _ in back]  # an arc with radius 0.6 dips 0.3 x span
    y_min = -(max(dips) + 0.55) if back else -0.75  # room for the label and the legend
    y_max = 1.55 if above else 0.45
    return y_min, y_max, columns


def _draw_flow(ax, steps, above, back) -> None:
    """The steps inside one node, left to right, with an optional tool loop and back arrows."""
    y_min, y_max, columns = _flow_extent(steps, above, back)
    offset = (columns - len(steps)) / 2
    x_of = {i: i + offset for i in range(len(steps))}
    ax.set_axis_off()
    ax.set_xlim(-0.5, columns - 0.5)
    ax.set_ylim(y_min, y_max)

    patches = [_box(ax, x_of[i], 0, label, role) for i, (label, role) in enumerate(steps)]
    for i in range(len(steps) - 1):
        _arrow(ax, (x_of[i], 0), (x_of[i + 1], 0), patches[i], patches[i + 1])

    for i, (label, role, note) in above.items():
        tool = _box(ax, x_of[i], 1.05, label, role)
        _arrow(ax, (x_of[i], 0), (x_of[i], 1.05), patches[i], tool, rad=-0.45)
        _arrow(ax, (x_of[i], 1.05), (x_of[i], 0), tool, patches[i], rad=-0.45)
        ax.text(x_of[i] - 0.36, 0.52, "tool call", ha="right", va="center", fontsize=6.5, style="italic")
        ax.text(x_of[i] + 0.36, 0.52, "result", ha="left", va="center", fontsize=6.5, style="italic")
        ax.text(x_of[i] + BOX_WIDTH / 2 + 0.1, 1.05, note, ha="left", va="center", fontsize=6.5, color="#55A868")

    for src, dst, label in back:
        # From bottom edge to bottom edge; going right-to-left, a negative radius bends below the row.
        rad = -0.6 if x_of[src] > x_of[dst] else 0.6
        _arrow(ax, (x_of[src], -BOX_HEIGHT / 2), (x_of[dst], -BOX_HEIGHT / 2), rad=rad, dashed=True)
        dip = BOX_HEIGHT / 2 + 0.3 * abs(x_of[src] - x_of[dst])
        ax.text((x_of[src] + x_of[dst]) / 2, -dip - 0.05, label, ha="center", va="top", fontsize=6.5, style="italic")

    _legend(ax, {role for _, role in steps} | {role for _, role, _ in above.values()})


@matplotlib.rc_context(charts.STYLE)
def node_figure(kind: str, steps: list, above: dict | None = None, back: list | None = None) -> Figure:
    """The kind strip on top, the steps inside the node below it."""
    above, back = above or {}, back or []
    y_min, y_max, columns = _flow_extent(steps, above, back)
    flow_height = (y_max - y_min) * FIG_WIDTH / columns  # equal aspect ratio, so the arcs keep their shape
    gap = 0.15
    total = STRIP_HEIGHT + gap + flow_height
    fig = Figure(figsize=(FIG_WIDTH, total))
    _draw_strip(fig.add_axes((0, 1 - STRIP_HEIGHT / total, 1, STRIP_HEIGHT / total)), kind)
    _draw_flow(fig.add_axes((0, 0, 1, flow_height / total)), steps, above, back)
    return fig


@matplotlib.rc_context(charts.STYLE)
def pattern_figure(nodes: dict, edges: list, notes: list | None = None) -> Figure:
    """A small graph of nodes and edges: how the next node is chosen."""
    pairs = {(a, b) for a, b, *_ in edges}
    drawn = []  # (a, b, dashed, label, rad, label position)
    for a, b, dashed, label, *custom in edges:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]
        rad = custom[0] if custom else (0.2 if (b, a) in pairs else 0.0)  # two-way pair: bend both apart
        # The middle of an arc3 curve lies half-way between the chord's midpoint and its control point.
        mx = (xa + xb) / 2 + rad * (yb - ya) / 2
        my = (ya + yb) / 2 - rad * (xb - xa) / 2
        if rad == 0:
            my += 0.13  # straight edge: label just above the line, not on it
        drawn.append((a, b, dashed, label, rad, (mx, my)))

    xs = [x for x, *_ in nodes.values()] + [x for x, _, _ in notes or []]
    ys = [y for _, y, *_ in nodes.values()] + [pos[1] for *_, pos in drawn] + [y for _, y, _ in notes or []]
    x_lim = (min(xs) - 0.75, max(xs) + 0.75)
    y_lim = (min(ys) - 0.85, max(ys) + 0.5)  # extra room at the bottom for the legend
    scale = 1.25  # inches per unit, equal in x and y
    fig = Figure(figsize=((x_lim[1] - x_lim[0]) * scale, (y_lim[1] - y_lim[0]) * scale))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)

    patches = {key: _box(ax, x, y, label, role, width=1.0, height=0.55) for key, (x, y, label, role) in nodes.items()}
    for a, b, dashed, label, rad, (mx, my) in drawn:
        (xa, ya, *_), (xb, yb, *_) = nodes[a], nodes[b]
        _arrow(ax, (xa, ya), (xb, yb), patches[a], patches[b], rad=rad, dashed=dashed)
        if label:
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.5, style="italic",
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})
    for x, y, text in notes or []:
        ax.text(x, y, text, ha="center", va="center", fontsize=6.5, color="#555555")
    _legend(ax, {role for *_, role in nodes.values()})
    return fig


def build_images(image_dir: Path = IMAGE_DIR) -> list[Path]:
    """Write every image of the guide; returns the paths written."""
    image_dir.mkdir(parents=True, exist_ok=True)
    figures = {"workflow": charts.graph_diagram(build_workflow().get_graph())}
    figures |= {f"kind_{kind}": node_figure(kind, **spec) for kind, spec in KIND_DIAGRAMS.items()}
    figures |= {f"node_{name}": node_figure(**spec) for name, spec in NODE_DIAGRAMS.items()}
    figures |= {f"example_{name}": node_figure(**spec) for name, spec in EXAMPLE_DIAGRAMS.items()}
    figures |= {f"pattern_{name}": pattern_figure(**spec) for name, spec in PATTERN_DIAGRAMS.items()}
    paths = []
    for name, fig in figures.items():
        path = image_dir / f"{name}.png"
        fig.savefig(path, dpi=130, facecolor="white")
        paths.append(path)
    return paths


if __name__ == "__main__":
    for written in build_images():
        print(f"Wrote {written.relative_to(config.ROOT)}")
