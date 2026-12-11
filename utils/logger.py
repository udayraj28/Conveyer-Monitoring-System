"""Logging setup shared by the CLI and the dashboard."""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path | None:
    """Configure the root logger (console + optional file). Safe to call repeatedly.

    Returns the log file path, or ``None`` if only console logging is active.
    """
    root = logging.getLogger()
    root.setLevel(level)
    if not any(getattr(h, "_conveyor_console", False) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(_FORMAT))
        console._conveyor_console = True  # type: ignore[attr-defined]
        root.addHandler(console)

    log_path: Path | None = None
    if log_dir is not None and not any(getattr(h, "_conveyor_file", False) for h in root.handlers):
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(logging.Formatter(_FORMAT))
            file_handler._conveyor_file = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)
        except OSError as exc:  # read-only disk etc. must not stop monitoring
            logging.getLogger(__name__).warning("File logging disabled: %s", exc)
            log_path = None
    return log_path
