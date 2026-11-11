"""A session groups the reporting dates of one run and owns its output folder."""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import config


@dataclass
class Session:
    id: str
    folder: Path
    results: dict[str, dict] = field(default_factory=dict)  # reporting date -> final state


def start_session(outputs_folder: str | Path | None = None) -> Session:
    """Create `<outputs_folder>/<session id>/` (default: `outputs/`) and return the session."""
    session_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    folder = Path(outputs_folder or config.OUTPUTS_DIR) / session_id
    folder.mkdir(parents=True)
    return Session(id=session_id, folder=folder)
