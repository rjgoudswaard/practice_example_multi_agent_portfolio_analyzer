"""PDF report for one reporting date.

`build_report(result, path)` is called by `core/results.py`. Its name,
arguments and output path are a fixed contract; everything inside may change.
"""

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

STYLES = getSampleStyleSheet()
TABLE_STYLE = TableStyle(
    [
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ebf2")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
)


def _paragraph(text: str, style: str = "BodyText") -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), STYLES[style])


def _table(rows: list[list], column_widths: list[float]) -> Table:
    # Wrap cell text in Paragraphs so long rationales break over several lines.
    cell_style = STYLES["BodyText"].clone("cell", fontSize=7.5, leading=9)
    wrapped = [[Paragraph(escape(str(cell)), cell_style) for cell in row] for row in rows]
    table = Table(wrapped, colWidths=[width * cm for width in column_widths], repeatRows=1)
    table.setStyle(TABLE_STYLE)
    return table


def build_report(result: dict, path: str | Path) -> None:
    """Write the report of one reporting date (`result` = final workflow state) to `path`."""
    stats = {row["asset_id"]: row for row in result["asset_stats"]}
    signals = {row["asset_id"]: row for row in result.get("signals", [])}
    weights = result["final_weights"]
    proposed = result.get("proposed_weights", {})
    status = "APPROVED" if result.get("approved") else "NOT APPROVED: constraints breached"

    story = [
        _paragraph(f"Market intelligence report: {result['reporting_date']}", "Title"),
        _paragraph(f"Portfolio status: {status}. Practice run on synthetic data."),
        _paragraph("Market analyst", "Heading2"),
        _paragraph(result.get("analyst_summary", "")),
        Spacer(1, 0.3 * cm),
    ]

    signal_rows = [["Asset", "Signal", "Return", "Volatility", "Rationale"]]
    for asset_id, row in stats.items():
        signal = signals.get(asset_id, {})
        signal_rows.append(
            [
                asset_id,
                signal.get("signal", "-"),
                f"{row['mean_return']:.1%}",
                f"{row['volatility']:.1%}",
                signal.get("rationale", ""),
            ]
        )
    story.append(_table(signal_rows, [3.2, 1.3, 1.3, 1.5, 9.7]))

    story += [_paragraph("Portfolio manager", "Heading2"), _paragraph(result.get("pm_rationale", "")), Spacer(1, 0.3 * cm)]
    weight_rows = [["Asset", "Class", "Jurisdiction", "Proposed", "Final"]]
    for asset_id, row in stats.items():
        if weights.get(asset_id, 0) > 0 or proposed.get(asset_id, 0) > 0:
            weight_rows.append(
                [
                    asset_id,
                    row["asset_class"],
                    row["jurisdiction"],
                    f"{proposed.get(asset_id, 0):.1%}",
                    f"{weights.get(asset_id, 0):.1%}",
                ]
            )
    story.append(_table(weight_rows, [4.5, 3.5, 2.5, 2.5, 2.5]))

    story += [_paragraph("Risk review", "Heading2")]
    exposure_rows = [["Limit", "Exposure"]] + [[name, f"{value:.1%}"] for name, value in result["exposures"].items()]
    story.append(_table(exposure_rows, [6, 3]))
    story.append(Spacer(1, 0.3 * cm))
    adjustments = result.get("risk_adjustments") or ["No adjustment was needed."]
    story.append(_paragraph("Adjustments by the deterministic risk review: " + "; ".join(adjustments)))
    if result.get("breaches"):
        story.append(_paragraph("Constraints still breached: " + "; ".join(result["breaches"])))
    story += [_paragraph("Risk manager", "Heading2"), _paragraph(result.get("risk_commentary", ""))]

    story.append(_paragraph("Traceability", "Heading2"))
    tool_calls = result.get("analyst_tool_calls") or []
    calls_text = "; ".join(f"{call['tool']}({call['arguments']})" for call in tool_calls) or "none"
    run_stats = result.get("run_stats", {})
    story.append(
        _paragraph(
            f"Analyst tool calls: {calls_text}\n"
            f"Run time: {run_stats.get('seconds', '-')} s. Tokens: {run_stats.get('input_tokens', '-')} in, "
            f"{run_stats.get('output_tokens', '-')} out."
        )
    )

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm).build(story)
