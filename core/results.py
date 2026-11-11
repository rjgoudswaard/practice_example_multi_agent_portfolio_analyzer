"""Saving results: one PDF per reporting date and one weights.csv per session.

Each file's SHA-256 is written to the log. At the hackathon the hashes are
stored with the trace and recomputed by the organisers, which is why output
files must never be edited by hand.
"""

import hashlib
import logging
from pathlib import Path

import pandas as pd

from core.session import Session
from utils.report import build_report

logger = logging.getLogger("agents")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_date_result(session: Session, reporting_date: str, result: dict) -> Path:
    """Write the PDF report of one reporting date and remember the result."""
    path = session.folder / f"{reporting_date}.pdf"
    build_report(result, path)
    session.results[reporting_date] = result
    logger.info("report %s sha256=%s", path.name, _sha256(path))
    return path


def write_weights(session: Session, reporting_dates: list[str]) -> Path:
    """Write weights.csv (one row per date, one column per asset) once every date is approved."""
    missing = [date for date in reporting_dates if date not in session.results]
    if missing:
        raise RuntimeError(f"weights.csv not written: no result for {missing}")
    rejected = [date for date in reporting_dates if not session.results[date].get("approved")]
    if rejected:
        raise RuntimeError(f"weights.csv not written: constraints still breached on {rejected}")

    weights = pd.DataFrame({date: session.results[date]["final_weights"] for date in reporting_dates}).T
    weights.index.name = "date"
    path = session.folder / "weights.csv"
    weights.round(6).to_csv(path)
    logger.info("weights %s sha256=%s", path.name, _sha256(path))
    return path
