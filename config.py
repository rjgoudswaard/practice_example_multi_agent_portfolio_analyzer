"""Project settings: universe files, reporting dates, constraints, model choice.

Everything that the organisers might change on the day (dates, limits, model)
lives here, so prompts and nodes never hardcode it.
"""

from pathlib import Path

ROOT = Path(__file__).parent

# --- Data -----------------------------------------------------------------
DATA_DIR = ROOT / "data"
ASSETS_FILE = DATA_DIR / "assets.csv"
ASSETS_METADATA_FILE = DATA_DIR / "assets-metadata.csv"

# --- Outputs ----------------------------------------------------------------
OUTPUTS_DIR = ROOT / "outputs"
LOG_FILE = ROOT / "agents.log"

# --- Run parameters ---------------------------------------------------------
REPORTING_DATES = [
    "2025-10-31",
    "2025-11-28",
    "2025-12-30",
    "2026-01-31",
    "2026-02-28",
    "2026-03-31",
]

# Trading days of history used for the statistics (about one year).
LOOKBACK_DAYS = 252

# Model passed to get_llm(). Any Claude Code model name or alias works,
# e.g. "claude-opus-5-5", "sonnet", "haiku".
MODEL = "claude-opus-5-5"

# --- Investment constraints -------------------------------------------------
# Each group cap limits the summed weight of all assets whose metadata
# `column` equals `value`. Add a line here to add a constraint.
CONSTRAINTS = {
    "long_only": True,
    "group_caps": [
        {"name": "Equities", "column": "asset_class", "value": "equity", "max": 0.40},
        {"name": "US jurisdiction", "column": "jurisdiction", "value": "US", "max": 0.20},
        {"name": "Corporate bonds", "column": "asset_class", "value": "corporate_bond", "max": 0.20},
    ],
}

# How often the deterministic rebalance may run before the date is rejected.
MAX_REBALANCES = 1

# Upper bound on graph steps per reporting date (LangGraph recursion limit).
RECURSION_LIMIT = 30
