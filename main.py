"""Run the workflow for the reporting dates from the command line.

    python main.py                         # all dates in config.REPORTING_DATES
    python main.py --dates 2025-10-31      # one or more chosen dates
    python main.py --model haiku           # another model
"""

import argparse

import config
from core.results import write_weights
from core.run import run_date
from core.session import start_session
from systems.workflow import build_workflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent portfolio analyzer")
    parser.add_argument("--dates", nargs="+", default=config.REPORTING_DATES, help="Reporting dates (YYYY-MM-DD)")
    parser.add_argument("--model", default=config.MODEL, help="Model id passed to get_llm()")
    args = parser.parse_args()

    workflow = build_workflow()
    session = start_session()
    print(f"Session {session.id} -> {session.folder}")

    for date in args.dates:
        result = run_date(workflow, date, session, model=args.model)
        stats = result["run_stats"]
        status = "approved" if result["approved"] else "NOT approved"
        print(f"{date}: {status}, {stats['seconds']} s, {stats['input_tokens']} + {stats['output_tokens']} tokens")

    print(f"Weights written to {write_weights(session, args.dates)}")


if __name__ == "__main__":
    main()
