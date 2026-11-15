"""Tools the agents can call.

LangChain concept: a tool is a normal function plus a description the model
reads. The model never runs it: it asks for a call, and the agent loop runs the
function and sends the result back. The `args_schema` validates the model's
arguments before the function runs; a rejected call goes back to the model as
an error message so it can correct itself.
"""

from typing import Literal

from langchain.tools import ToolRuntime as LC_ToolRuntime
from langchain.tools import tool as LC_tool
from pydantic import BaseModel, Field

from systems.state import RunContext
from utils.data import read_assets, read_assets_metadata
from utils.metrics import asset_statistics


class AssetStatisticsArgs(BaseModel):
    lookback_days: int = Field(ge=20, le=365, description="Number of trading days of history, 20 to 365.")
    asset_class: Literal["government_bond", "corporate_bond", "equity", "cash"] | None = Field(
        default=None, description="Only return this asset class. Leave empty for all assets."
    )


@LC_tool(args_schema=AssetStatisticsArgs)
def get_asset_statistics(lookback_days: int, asset_class: str | None = None, *, runtime: LC_ToolRuntime[RunContext]) -> str:
    """Annualised mean return, volatility and Sharpe-like score per asset over the last `lookback_days` trading days before the reporting date."""
    try:
        # The date comes from the runtime context, not from the model: no look-ahead.
        prices = read_assets(as_of=runtime.context.reporting_date)
        stats = asset_statistics(prices, lookback_days)
        if asset_class is not None:
            metadata = read_assets_metadata()
            stats = stats[metadata.loc[stats.index, "asset_class"] == asset_class]
        return stats.to_csv()
    except Exception as error:  # return the error to the model instead of crashing the run
        return f"Error: {error}"
