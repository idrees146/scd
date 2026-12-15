"""Structured audit log: one JSON object per line. Never receives patron data or secrets."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

LOGGER_NAME = "holddemand"
FORBIDDEN_KEYS = {"borrowernumber", "cardnumber", "surname", "firstname", "email", "token"}


def setup(path: str | Path, level: str = "INFO") -> logging.Logger:
    """Send audit lines to a file (created if missing)."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def event(name: str, **fields) -> None:
    """Write one audit event. Keys that could hold personal data are refused."""
    bad = FORBIDDEN_KEYS & set(fields)
    if bad:
        raise ValueError(f"refusing to log personal or secret fields: {sorted(bad)}")
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "event": name, **fields}
    logging.getLogger(LOGGER_NAME).info(json.dumps(record, default=str))
