"""Run the workflow for one reporting date and record timing and token usage."""

import logging
import time

from langchain_core.callbacks import get_usage_metadata_callback

import config
from core.results import save_date_result
from core.session import Session
from systems.state import RunContext

logger = logging.getLogger("agents")


def _setup_logging() -> None:
    if not logger.handlers:
        handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)


def run_date(workflow, reporting_date: str, session: Session, model: str | None = None) -> dict:
    """Run `workflow` for `reporting_date`, save its PDF in the session folder, return the final state."""
    _setup_logging()
    context = RunContext(
        reporting_date=reporting_date,
        model=model or config.MODEL,
        lookback_days=config.LOOKBACK_DAYS,
        constraints=config.CONSTRAINTS,
        max_rebalances=config.MAX_REBALANCES,
    )

    started = time.perf_counter()
    # The callback adds up the token usage of every model call made inside the block.
    with get_usage_metadata_callback() as usage:
        result = workflow.invoke(
            {},
            context=context,
            config={"run_name": f"reporting_date {reporting_date}", "recursion_limit": config.RECURSION_LIMIT},
        )
    seconds = time.perf_counter() - started

    input_tokens = sum(u.get("input_tokens", 0) for u in usage.usage_metadata.values())
    output_tokens = sum(u.get("output_tokens", 0) for u in usage.usage_metadata.values())
    result["reporting_date"] = reporting_date
    result["run_stats"] = {"seconds": round(seconds, 1), "input_tokens": input_tokens, "output_tokens": output_tokens}
    logger.info(
        "session=%s date=%s model=%s seconds=%.1f input_tokens=%d output_tokens=%d approved=%s",
        session.id, reporting_date, context.model, seconds, input_tokens, output_tokens, result.get("approved"),
    )

    save_date_result(session, reporting_date, result)
    return result
