"""Deterministic checks on what an agent claims, compared with what it did.

A model can write things that are not true about its own work, e.g. "the tool
was unavailable" when it never called the tool. These checks compare the
agent's text with its recorded tool calls and return a list of flags: plain
sentences for a human reviewer. They make no model calls.

The text checks are keyword heuristics: they catch common contradictions, not
every one, and may occasionally flag a harmless sentence. That trade-off is fine
for a flag that asks a human to look, not for an automatic decision.
"""

import re

# A sentence that is about the tool or the data window ...
TOOL_WORDS = re.compile(r"get_asset_statistics|\btools?\b|short(?:er)?[- ](?:term|window)|\bwindows?\b", re.IGNORECASE)
# ... and says that something did not work.
FAILURE_WORDS = re.compile(
    r"\b(unavailable|not available|could not|couldn't|cannot|can't|failed|fails|error|unable|not (?:be )?run)\b",
    re.IGNORECASE,
)
# "63-day", "60 trading days", "252-day"
WINDOW = re.compile(r"\b(\d{2,3})[- ](?:trading[- ])?days?\b", re.IGNORECASE)


def _sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


def check_analyst(
    summary: str, signals: list[dict], tool_calls: list[dict], universe: list[str], lookback_days: int
) -> list[str]:
    """Flags where the analyst's summary or rationales contradict its tool calls or the universe."""
    flags = []
    texts = [("Summary", summary)] + [(f"Rationale {s['asset_id']}", s.get("rationale", "")) for s in signals]
    succeeded = [call for call in tool_calls if call.get("ok")]

    if not tool_calls:
        flags.append("The analyst made no tool call, although its instructions require one short-window check.")

    # 1. Claims that the tool failed, while the trace says otherwise.
    for where, text in texts:
        for sentence in _sentences(text):
            if not (TOOL_WORDS.search(sentence) and FAILURE_WORDS.search(sentence)):
                continue
            if not tool_calls:
                flags.append(f'{where} says the tool failed or was unavailable, but it was never called: "{sentence}"')
            elif succeeded:
                flags.append(
                    f'{where} says the tool failed, but {len(succeeded)} call(s) returned data: "{sentence}"'
                )

    # 2. Cited windows that were never computed.
    computed = {lookback_days} | {call["arguments"].get("lookback_days") for call in succeeded}
    for where, text in texts:
        cited = {int(days) for days in WINDOW.findall(text)} - computed
        if cited:
            flags.append(
                f"{where} cites a {', '.join(f'{d}-day' for d in sorted(cited))} window, but only "
                f"{', '.join(f'{d}-day' for d in sorted(computed))} statistics were computed."
            )

    # 3. One signal per asset in the universe.
    ids = [signal["asset_id"] for signal in signals]
    missing = sorted(set(universe) - set(ids))
    unknown = sorted(set(ids) - set(universe))
    duplicated = sorted({asset for asset in ids if ids.count(asset) > 1})
    if missing:
        flags.append(f"No signal for {len(missing)} asset(s): {', '.join(missing)}.")
    if unknown:
        flags.append(f"Signals for assets outside the universe: {', '.join(unknown)}.")
    if duplicated:
        flags.append(f"More than one signal for: {', '.join(duplicated)}.")

    return flags
