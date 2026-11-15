"""PDF report for one reporting date.

`build_report(result, path)` is called by `core/results.py`. Its name,
arguments and output path are a fixed contract; everything inside may change.

Layout:
- cover page;
- contents (generated from the headings, with page numbers and PDF bookmarks);
- executive summary (unnumbered): key figures and points for attention (code),
  then headline, key messages, positioning, risks and review points (report writer);
- 1   how the report was made: the workflow graph and the path this run took;
- 2-7 one section per node, each headed by a small diagram that highlights where
      in the graph the reader is, then the report writer's commentary, then the
      node's own output (the agents' texts are kept as the source);
- 8   controls and checks: approval against the limits, consistency checks on
      the analyst and on the report writer.

If the report writer produced nothing, the report falls back to the agents' own texts.

The charts come from `utils/charts.py`, the same functions the notebook uses.
"""

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate, Paragraph, Spacer, Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

import config
from utils import charts

REPORT_TITLE = "Reserve Portfolio Review"
COVER_BANNER_HEIGHT = 15 * cm  # the data image across the top of the cover page

STYLES = getSampleStyleSheet()
CELL = STYLES["BodyText"].clone("cell", fontSize=7.5, leading=9)
NOTE = STYLES["BodyText"].clone("note", fontSize=8.5, leading=11, textColor=colors.HexColor("#555555"))
LABEL = STYLES["BodyText"].clone("label", fontSize=7.5, leading=9, textColor=colors.HexColor("#555555"))
FIGURE = STYLES["BodyText"].clone("figure", fontSize=15, leading=18, fontName="Helvetica-Bold")
COVER_SUB = STYLES["BodyText"].clone("cover_sub", fontSize=14, leading=18, textColor=colors.HexColor("#1f4e79"))
PAGE_WIDTH = A4[0] - 4 * cm  # usable width between the margins
TABLE_STYLE = TableStyle(
    [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ebf2")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
)
BANNER_COLOURS = {  # (background, border)
    "ok": ("#dff0d8", "#3c763d"),
    "warning": ("#fcf8e3", "#8a6d3b"),
    "error": ("#f2dede", "#a94442"),
    "neutral": ("#f4f6f9", "#c9d3e0"),
}

# One section per node (or per group of nodes): title and what the reader should know.
NODE_PAGES = [
    (
        ("statistics",),
        "Statistics (Python)",
        "Reads asset prices up to the reporting date only (no look-ahead) and computes per asset, over the last "
        f"{config.LOOKBACK_DAYS} trading days: annualised mean return, volatility and a Sharpe-like score "
        "(return / volatility). No model is involved.",
    ),
    (
        ("analyst",),
        "Market analyst (LLM agent with a tool)",
        "A LangChain agent receives the statistics and may call the get_asset_statistics tool (for example with a "
        "shorter window) before answering. Its answer is validated against a schema: a summary plus one "
        "high / neutral / low signal per asset, each with a rationale.",
    ),
    (
        ("portfolio_manager",),
        "Portfolio manager (LLM, structured output)",
        "One model call that must return weights plus a rationale in a fixed schema. Python then cleans the weights: "
        "unknown assets are dropped, negative weights set to zero, and the total scaled to 100%. The prompt lists "
        "the constraints, but nothing forces the model to respect them: that is the next step's job.",
    ),
    (
        ("risk_review", "rebalance"),
        "Risk review and rebalance (Python)",
        "Deterministic code checks the proposal against every constraint. If a limit is breached, the rebalance "
        "step scales each over-limit group down to its cap and moves the freed weight to assets outside every "
        "capped group (euro-area government bonds and cash); then the review checks again. The model never has "
        "the final say on limits.",
    ),
    (
        ("risk_manager",),
        "Risk manager (LLM, plain text)",
        "One plain model call that explains the final portfolio to the investment committee, using only the "
        "numbers it is given. Its text is for people only; no code consumes it.",
    ),
    (
        ("report_writer",),
        "Report writer (LLM, structured output)",
        "One model call that writes the prose of this report (the executive summary and the commentary at the "
        "start of each section) from a briefing assembled by code: the other agents' texts, the key figures and "
        "the checks. It takes no decisions and changes no figures; code checks every percentage it quotes.",
    ),
]


# --- Document with a table of contents ----------------------------------------------------


class ReportDocument(BaseDocTemplate):
    """A4 document with a cover template (no footer) and a body template (footer).

    Headings made by `Headings` carry a `toc_level`; after each one is placed on
    a page, it is reported to the table of contents and added as a PDF bookmark.
    `multiBuild` lays the document out twice so the contents get page numbers.
    """

    def __init__(self, path: str, reporting_date: str, draw_cover):
        super().__init__(path, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.5 * cm,
                         bottomMargin=2 * cm, title=f"{REPORT_TITLE} {reporting_date}")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="normal")

        def footer(canvas, document):
            canvas.saveState()
            canvas.setFont("Helvetica", 7.5)
            canvas.setFillColor(colors.grey)
            canvas.drawString(2 * cm, 1.2 * cm, f"{REPORT_TITLE} {reporting_date}")
            canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {document.page}")
            canvas.restoreState()

        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame], onPage=draw_cover),  # banner drawn straight on the canvas
            PageTemplate(id="body", frames=[frame], onPage=footer),
        ])

    def afterFlowable(self, flowable):
        level = getattr(flowable, "toc_level", None)
        if level is None:
            return
        text = flowable.getPlainText()
        self.canv.bookmarkPage(flowable.toc_key)
        self.canv.addOutlineEntry(text, flowable.toc_key, level=level)
        self.notify("TOCEntry", (level, text, self.page, flowable.toc_key))


class Headings:
    """Makes numbered section (1, 2, ...) and sub-section (1.1, 1.2, ...) headings for the contents."""

    def __init__(self):
        self.section = 0
        self.subsection = 0
        self.count = 0

    def _heading(self, text: str, level: int) -> Paragraph:
        self.count += 1
        heading = Paragraph(escape(text), STYLES["Heading1" if level == 0 else "Heading2"])
        heading.toc_level = level
        heading.toc_key = f"heading-{self.count}"
        return heading

    def unnumbered(self, title: str) -> Paragraph:
        return self._heading(title, 0)

    def section_heading(self, title: str) -> Paragraph:
        self.section += 1
        self.subsection = 0
        return self._heading(f"{self.section}  {title}", 0)

    def subsection_heading(self, title: str) -> Paragraph:
        self.subsection += 1
        return self._heading(f"{self.section}.{self.subsection}  {title}", 1)


# --- Building blocks ------------------------------------------------------------------------


def _paragraph(text: str, style: str | ParagraphStyle = "BodyText") -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), STYLES[style] if isinstance(style, str) else style)


def _table(rows: list[list], column_widths: list[float]) -> Table:
    # Wrap cell text in Paragraphs so long rationales break over several lines.
    wrapped = [[Paragraph(escape(str(cell)), CELL) for cell in row] for row in rows]
    table = Table(wrapped, colWidths=[width * cm for width in column_widths], repeatRows=1)
    table.setStyle(TABLE_STYLE)
    return table


def _figure(fig, width: float = PAGE_WIDTH) -> Image:
    """A matplotlib figure as an image `width` wide (keeps the aspect ratio)."""
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=200)
    buffer.seek(0)
    fig_width, fig_height = fig.get_size_inches()
    return Image(buffer, width=width, height=width * fig_height / fig_width)


def _banner(title: str, lines: list[str], kind: str) -> Table:
    """A coloured box: bold title plus optional bullet lines."""
    background, border = BANNER_COLOURS[kind]
    content = [Paragraph(f"<b>{escape(title)}</b>", STYLES["BodyText"])]
    content += [Paragraph(f"• {escape(line)}", CELL) for line in lines]
    banner = Table([[content]], colWidths=[PAGE_WIDTH])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(background)),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(border)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return banner


def _tiles(tiles: list[tuple[str, str, str, str]]) -> Table:
    """A row of key-figure tiles: (label, figure, detail, colour kind) each."""
    cells = [
        [Paragraph(escape(label), LABEL), Paragraph(escape(figure), FIGURE), Paragraph(escape(detail), LABEL)]
        for label, figure, detail, _ in tiles
    ]
    table = Table([cells], colWidths=[PAGE_WIDTH / len(tiles)] * len(tiles))
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]
    for column, (*_, kind) in enumerate(tiles):
        background, border = BANNER_COLOURS[kind]
        style += [
            ("BACKGROUND", (column, 0), (column, 0), colors.HexColor(background)),
            ("BOX", (column, 0), (column, 0), 0.75, colors.white),  # white gaps between tiles
            ("LINEABOVE", (column, 0), (column, 0), 2.5, colors.HexColor(border)),
        ]
    table.setStyle(TableStyle(style))
    return table


def _pct(value: float) -> str:
    return f"{value:.1%}"


def _trace_note(entry: dict) -> str:
    """One line on what a node run did, for the process table."""
    if entry["node"] == "risk_review":
        return "breaches: " + "; ".join(entry["breaches"]) if entry.get("breaches") else "no breaches"
    if entry["node"] == "rebalance":
        return "; ".join(entry.get("adjustments") or []) or "no change"
    note = "wrote " + ", ".join(entry.get("wrote", []))
    if entry.get("flags"):
        note += f"; {entry['flags']} consistency flag(s) for human review"
    return note


# --- Front matter ------------------------------------------------------------------------------


def _cover_drawer(reporting_date: str):
    """Returns the function that paints the cover banner: the data image full-bleed, the title on top."""
    buffer = BytesIO()
    charts.cover_image(reporting_date, width_cm=A4[0] / cm, height_cm=COVER_BANNER_HEIGHT / cm).savefig(
        buffer, format="png", dpi=200
    )
    buffer.seek(0)
    image = ImageReader(buffer)
    day = pd.Timestamp(reporting_date)
    date_text = f"{day.day} {day:%B %Y}"  # "31 October 2025"

    def draw_cover(canvas, document):
        width, height = A4
        bottom = height - COVER_BANNER_HEIGHT
        TEXT_LEFT = 2 * cm + 6  # same left edge as the text frame (2 cm margin + 6 pt padding)
        canvas.saveState()
        canvas.drawImage(image, 0, bottom, width=width, height=COVER_BANNER_HEIGHT)
        canvas.setFillColor(colors.HexColor("#9fc3e6"))
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(TEXT_LEFT, bottom + 4.3 * cm, "MARKET INTELLIGENCE  ·  RESERVE MANAGEMENT")
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 34)
        canvas.drawString(TEXT_LEFT, bottom + 2.8 * cm, REPORT_TITLE)
        canvas.setFont("Helvetica", 16)
        canvas.drawString(TEXT_LEFT, bottom + 1.6 * cm, date_text)
        canvas.restoreState()

    return draw_cover


def _cover_page() -> list:
    """What flows below the banner (the banner itself is painted by `_cover_drawer`)."""
    return [
        Spacer(1, COVER_BANNER_HEIGHT - 1.5 * cm + 1.2 * cm),  # skip the banner (top margin is 1.5 cm)
        _paragraph("Market view, positioning and risk review", COVER_SUB),
        Spacer(1, 0.6 * cm),
        _paragraph(
            "Produced by a multi-agent workflow (LangGraph). Language models give judgement and explanation; "
            "deterministic code computes the statistics, enforces the investment limits and checks the agents' "
            "claims. This report is decision support for a human committee, not a decision.",
        ),
        Spacer(1, 0.3 * cm),
        _paragraph("Practice run on synthetic data.", NOTE),
        Spacer(1, 5 * cm),
        _paragraph(
            "Cover: daily index levels of every investable asset up to the reporting date, rebased and on a log "
            "scale. Blue: government bonds; orange: corporate bonds; red: equities; grey: cash.",
            NOTE,
        ),
        NextPageTemplate("body"),
        PageBreak(),
    ]


def _contents_page() -> list:
    contents = TableOfContents()
    contents.levelStyles = [
        ParagraphStyle("toc0", fontName="Helvetica-Bold", fontSize=11, leading=16, spaceBefore=6),
        ParagraphStyle("toc1", fontName="Helvetica", fontSize=9.5, leading=13, leftIndent=0.8 * cm),
    ]
    return [_paragraph("Contents", "Title"), Spacer(1, 0.3 * cm), contents, PageBreak()]


def _bullets(lines: list[str]) -> list[Paragraph]:
    return [Paragraph(f"• {escape(line)}", STYLES["BodyText"]) for line in lines]


def _commentary(result: dict, section: str) -> list:
    """The report writer's commentary for one section, set apart by a blue bar (empty if there is none)."""
    texts = [item["text"] for item in (result.get("report_draft") or {}).get("sections", []) if item["section"] == section]
    if not texts:
        return []
    box = Table([[[_paragraph(texts[0]), _paragraph("Commentary by the report writer agent.", LABEL)]]],
                colWidths=[PAGE_WIDTH])
    box.setStyle(TableStyle([
        ("LINEBEFORE", (0, 0), (0, 0), 2.5, colors.HexColor("#4C72B0")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f6f9")),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return [Spacer(1, 0.2 * cm), box, Spacer(1, 0.2 * cm)]


def _executive_summary(result: dict, headings: Headings, sections: dict[str, int]) -> list:
    analyst_flags = result.get("analyst_flags") or []
    report_flags = result.get("report_flags") or []
    flags = analyst_flags + report_flags
    draft = result.get("report_draft") or {}
    limits = {cap["name"]: cap["max"] for cap in config.CONSTRAINTS["group_caps"]}
    approved = result.get("approved")

    tiles = [("Portfolio status", "Approved" if approved else "Not approved",
              "every limit met" if approved else f"{len(result.get('breaches') or [])} limit(s) breached",
              "ok" if approved else "error")]
    for name, exposure in result["exposures"].items():
        tiles.append((name, _pct(exposure), f"limit {_pct(limits[name])}",
                      "error" if exposure > limits[name] + 1e-6 else "neutral"))
    tiles.append(("Review flags", str(len(flags)), "consistency checks", "warning" if flags else "ok"))

    # Points for attention are written by code, not by a model.
    attention = []
    if not approved:
        attention.append(f"Constraints still breached: {'; '.join(result.get('breaches') or [])} "
                         f"(section {sections['controls']}).")
    if result.get("risk_adjustments"):
        attention.append(f"The risk review changed the proposal: {'; '.join(result['risk_adjustments'])} "
                         f"(section {sections['risk_review']}).")
    if analyst_flags:
        attention.append(f"{len(analyst_flags)} consistency flag(s) on the analyst's output need human review "
                         f"(section {sections['controls']}).")
    if report_flags:
        attention.append(f"{len(report_flags)} flag(s) on the report writer's text need human review "
                         f"(section {sections['controls']}).")
    if not attention:
        attention.append("No limit breaches, no adjustments by the risk review and no consistency flags.")

    story = [headings.unnumbered("Executive summary")]
    if draft.get("headline"):
        story.append(_paragraph(draft["headline"], "Heading3"))
    story += [
        _paragraph(f"Reporting date {result['reporting_date']}. Reserve portfolio of "
                   f"{len(result['asset_stats'])} investable indices.", NOTE),
        Spacer(1, 0.3 * cm),
        _tiles(tiles),
        _paragraph("Points for attention", "Heading3"),
        *_bullets(attention),
    ]
    if draft:
        def refs(sources: list[str]) -> str:
            numbers = sorted({sections[source] for source in sources if source in sections})
            return f" (section {', '.join(map(str, numbers))})" if numbers else ""

        story += [
            _paragraph("Key messages", "Heading3"),
            *_bullets([message["text"] + refs(message.get("sources", [])) for message in draft["key_messages"]]),
            _paragraph("Positioning", "Heading3"),
            _paragraph(draft["positioning"]),
            _paragraph("Main risks", "Heading3"),
            *_bullets(draft["main_risks"]),
            _paragraph("For the committee to review", "Heading3"),
            *_bullets(draft["watch_points"]),
            _paragraph(f"Written by the report writer agent (section {sections['report_writer']}) from the other "
                       f"agents' outputs; the percentages it quotes are checked by code (section "
                       f"{sections['controls']}).", NOTE),
        ]
    else:  # the writer failed: fall back to the agents' own texts
        story += [
            _paragraph("Key messages", "Heading3"),
            _paragraph(result.get("risk_commentary", "")),
            _paragraph(f"Written by the risk manager agent (section {sections['risk_manager']}).", NOTE),
            _paragraph("Market view", "Heading3"),
            _paragraph(result.get("analyst_summary", "")),
            _paragraph(f"Written by the market analyst agent (section {sections['analyst']}).", NOTE),
        ]
    story.append(KeepTogether([
        _paragraph("Final allocation", "Heading3"),
        _figure(charts.allocation_chart(result, result["final_weights"], "Final weights"), PAGE_WIDTH * 0.9),
    ]))
    return story


# --- Numbered sections --------------------------------------------------------------------------


def _process_section(result: dict, graph, headings: Headings) -> list:
    trace = result.get("trace") or []
    run_stats = result.get("run_stats", {})
    story = [
        PageBreak(),
        headings.section_heading("How this report was made"),
        _paragraph(
            "The report is the output of a LangGraph workflow: a fixed graph of steps that share one state. Steps "
            "marked Python are deterministic code (statistics, constraint checks, rebalancing); steps marked LLM use "
            "a language model for judgement and explanation, and must answer in a validated format where code "
            "uses the result. The dashed edges are decisions made by a router function, not by a model."
        ),
        *_commentary(result, "process"),
        headings.subsection_heading("Workflow"),
        _figure(charts.graph_diagram(graph, trace)),
    ]
    if trace:
        story += [
            headings.subsection_heading("Path taken in this run"),
            _paragraph(" → ".join(entry["node"] for entry in trace)),
            Spacer(1, 0.2 * cm),
            _table(
                [["Step", "Node", "Type", "Seconds", "What it did"]]
                + [
                    [number, entry["node"], charts.NODE_KINDS.get(entry["node"], ""), entry["seconds"], _trace_note(entry)]
                    for number, entry in enumerate(trace, start=1)
                ],
                [1.1, 3.2, 3, 1.6, 8.1],
            ),
        ]
    story.append(
        _paragraph(
            f"Run time: {run_stats.get('seconds', '-')} s. Tokens: {run_stats.get('input_tokens', '-')} in, "
            f"{run_stats.get('output_tokens', '-')} out.",
            NOTE,
        )
    )
    return story


def _node_content(nodes: tuple[str, ...], result: dict, headings: Headings) -> list:
    """The results of one node section."""
    if nodes == ("statistics",):
        stats = charts.stats_frame(result)
        rows = [["Asset", "Class", "Jurisdiction", "Return", "Volatility", "Sharpe-like"]] + [
            [asset, row["asset_class"], row["jurisdiction"], _pct(row["mean_return"]), _pct(row["volatility"]),
             f"{row['sharpe_like']:.2f}"]
            for asset, row in stats.sort_values(["asset_class", "jurisdiction"]).iterrows()
        ]
        return [
            headings.subsection_heading("Risk and return"),
            _figure(charts.risk_return_chart(result), PAGE_WIDTH * 0.9),
            headings.subsection_heading("Statistics per asset"),
            _table(rows, [3.6, 3.2, 2.2, 2.4, 2.4, 2.4]),
        ]

    if nodes == ("analyst",):
        tool_calls = result.get("analyst_tool_calls") or []
        calls_text = "; ".join(
            f"{call['tool']}({call['arguments']})" + ("" if call.get("ok", True) else " returned an error")
            for call in tool_calls
        ) or "none"
        signals = charts.signals_frame(result)
        order = {"high": 0, "neutral": 1, "low": 2, "missing": 3}
        signals = signals.sort_values(["signal", "sharpe_like"], key=lambda s: s.map(order) if s.name == "signal" else -s)
        rows = [["Asset", "Signal", "Sharpe-like", "Rationale"]] + [
            [asset, row["signal"], f"{row['sharpe_like']:.2f}", row["rationale"]] for asset, row in signals.iterrows()
        ]
        return [
            headings.subsection_heading("The analyst's own summary"),
            _paragraph(result.get("analyst_summary", "")),
            _paragraph(f"Tool calls made by the analyst: {calls_text}", NOTE),
            headings.subsection_heading("Signals against the numbers"),
            _figure(charts.signal_chart(result), PAGE_WIDTH * 0.9),
            headings.subsection_heading("Rationale per asset"),
            _table(rows, [3.4, 1.6, 1.8, 10.2]),
        ]

    if nodes == ("portfolio_manager",):
        return [
            headings.subsection_heading("The portfolio manager's rationale"),
            _paragraph(result.get("pm_rationale", "")),
            headings.subsection_heading("Proposed allocation"),
            _figure(charts.allocation_chart(result, result["proposed_weights"], "Proposed weights")),
        ]

    if nodes == ("risk_review", "rebalance"):
        loop = [entry for entry in result.get("trace") or [] if entry["node"] in nodes]
        weights = charts.weights_frame(result)
        rows = [["Asset", "Class", "Jurisdiction", "Proposed", "Final", "Change"]] + [
            [asset, row["asset_class"], row["jurisdiction"], _pct(row["proposed"]), _pct(row["final"]), f"{row['change']:+.1%}"]
            for asset, row in weights.iterrows()
        ]
        path = [Paragraph(f"<b>{escape(entry['node'])}</b>: {escape(_trace_note(entry))}", STYLES["BodyText"]) for entry in loop]
        if not loop:  # report built from a state without a trace
            path.append(_paragraph("Adjustments: " + ("; ".join(result.get("risk_adjustments") or []) or "none")))
        return [
            headings.subsection_heading("Path through the risk loop"),
            *path,
            headings.subsection_heading("Exposure per limit"),
            _figure(charts.exposure_chart(result, config.CONSTRAINTS), PAGE_WIDTH * 0.9),
            headings.subsection_heading("Proposed versus final weights"),
            _table(rows, [3.8, 3.2, 2.2, 2.6, 2.6, 2.6]),
        ]

    if nodes == ("risk_manager",):
        held = charts.weights_frame(result)
        held = held[held["final"] > 0]
        rows = [["Asset", "Class", "Jurisdiction", "Final weight"]] + [
            [asset, row["asset_class"], row["jurisdiction"], _pct(row["final"])] for asset, row in held.iterrows()
        ]
        return [
            headings.subsection_heading("The risk manager's commentary"),
            _paragraph(result.get("risk_commentary", "")),
            headings.subsection_heading("What the risk manager was given"),
            _paragraph("The final weights below, the exposure per limit, the adjustments of the risk review "
                       "and the asset statistics.", NOTE),
            Spacer(1, 0.2 * cm),
            _table(rows, [4.5, 4, 3, 3]),
        ]

    if nodes == ("report_writer",):
        draft = result.get("report_draft") or {}
        if not draft:
            return [_paragraph("The report writer produced no text for this date; the report shows the agents' own "
                               "texts instead (see section on controls).")]
        written = [item["section"] for item in draft.get("sections", [])]
        return [
            headings.subsection_heading("What the writer was given"),
            *_bullets([
                "The texts of the other agents: the analyst's summary, the portfolio manager's rationale and the "
                "risk manager's commentary.",
                "Key figures formatted by code: statistics and signals per asset, proposed and final weights per "
                "asset class and jurisdiction, exposure per limit, and the risk review's adjustments.",
                "The path the workflow took and the analyst consistency flags.",
            ]),
            headings.subsection_heading("What it wrote"),
            *_bullets([
                f"The headline, {len(draft.get('key_messages', []))} key messages, the positioning, "
                f"{len(draft.get('main_risks', []))} main risks and {len(draft.get('watch_points', []))} review "
                "points in the executive summary.",
                f"A commentary for {len(written)} sections: {', '.join(written)}.",
            ]),
            _paragraph("The writer's texts are shown in boxes with a blue bar, so they can always be told apart "
                       "from the agents' own words and from figures computed by code.", NOTE),
        ]
    return []


def _node_sections(result: dict, graph, headings: Headings) -> list:
    story = []
    trace = result.get("trace") or []
    for nodes, title, description in NODE_PAGES:
        story += [
            PageBreak(),
            _figure(charts.graph_diagram(graph, trace, current=nodes, compact=True)),
            KeepTogether([headings.section_heading(title), _paragraph(description, NOTE)]),
            *_commentary(result, nodes[0]),
            *_node_content(nodes, result, headings),
        ]
    return story


def _controls_section(result: dict, headings: Headings) -> list:
    flags = result.get("analyst_flags") or []
    limits = {cap["name"]: cap["max"] for cap in config.CONSTRAINTS["group_caps"]}
    limit_rows = [["Limit", "Exposure", "Maximum", "Headroom", "Status"]] + [
        [name, _pct(value), _pct(limits[name]), _pct(limits[name] - value),
         "met" if value <= limits[name] + 1e-6 else "BREACHED"]
        for name, value in result["exposures"].items()
    ]
    if result.get("approved"):
        approval = _banner("APPROVED: every constraint is met", [], "ok")
    else:
        approval = _banner("NOT APPROVED: constraints still breached", result.get("breaches") or [], "error")
    if flags:
        consistency = _banner(f"NEEDS REVIEW: {len(flags)} check(s) found the analyst's text inconsistent "
                              "with what it did", flags, "warning")
    else:
        consistency = _banner("Checks passed: the analyst's text matches its tool calls and covers every asset.",
                              [], "ok")
    report_flags = result.get("report_flags") or []
    if report_flags:
        writer_check = _banner(f"NEEDS REVIEW: {len(report_flags)} check(s) on the report writer's text",
                               report_flags, "warning")
    else:
        writer_check = _banner("Checks passed: every percentage the report writer quotes matches the results, "
                               "and every section has a commentary.", [], "ok")
    return [
        PageBreak(),
        headings.section_heading("Controls and checks"),
        _paragraph("The outcomes in this section are decided by deterministic code, not by a language model; "
                   "only the commentary box is written by the report writer.", NOTE),
        *_commentary(result, "controls"),
        headings.subsection_heading("Investment limits and approval"),
        _paragraph("The final weights are checked against every limit in the configuration. A portfolio that "
                   "breaches a limit is not approved and no weights are submitted for that date."),
        Spacer(1, 0.2 * cm),
        approval,
        Spacer(1, 0.3 * cm),
        _table(limit_rows, [5.8, 2.8, 2.8, 2.8, 2.8]),
        headings.subsection_heading("Analyst consistency checks"),
        _paragraph("Code compares what the analyst wrote with what its trace shows: whether it called its tool, "
                   "whether it claims a tool failure that did not happen, whether it cites data windows that were "
                   "never computed, and whether every asset has exactly one signal. A flag does not block the "
                   "portfolio; it asks a human to review the analyst's text."),
        Spacer(1, 0.2 * cm),
        consistency,
        headings.subsection_heading("Report writer checks"),
        _paragraph("Code checks that every percentage the report writer quotes is a rounding of a figure in the "
                   "results (weights, totals per asset class and jurisdiction, exposures, limits, statistics, "
                   "adjustments), and that it wrote a commentary for every section. It is a pattern check: it "
                   "catches invented or mistyped percentages, not every possible misstatement."),
        Spacer(1, 0.2 * cm),
        writer_check,
    ]


def build_report(result: dict, path: str | Path) -> None:
    """Write the report of one reporting date (`result` = final workflow state) to `path`."""
    from systems.workflow import build_workflow  # imported here: only needed to draw the graph

    graph = build_workflow().get_graph()
    headings = Headings()

    # The numbered sections are built first, so the executive summary can refer to their numbers.
    body = _process_section(result, graph, headings)
    sections = {}
    for number, (nodes, _, _) in enumerate(NODE_PAGES, start=headings.section + 1):
        sections.update({node: number for node in nodes})
    body += _node_sections(result, graph, headings)
    sections["controls"] = headings.section + 1
    body += _controls_section(result, headings)

    summary_headings = Headings()  # the summary heading is unnumbered; counted separately for unique keys
    summary_headings.count = headings.count
    story = (
        _cover_page()
        + _contents_page()
        + _executive_summary(result, summary_headings, sections)
        + body
    )
    document = ReportDocument(str(path), result["reporting_date"], _cover_drawer(result["reporting_date"]))
    document.multiBuild(story)
