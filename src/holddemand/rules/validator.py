"""Deterministic checks before the AI is called and after it answers."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

import numpy as np

from holddemand.domain import ForecastResult, Snapshot

MAX_REASON = 255
TAG = re.compile(r"<[^>]*>")


class ValidationError(ValueError):
    """Input that must not reach the AI component or the database."""


@dataclass
class InputCheck:
    """Titles allowed into the forecast and the reason each other title was skipped."""

    keep: np.ndarray
    skipped: dict[int, str] = field(default_factory=dict)


def check_snapshot(snap: Snapshot) -> InputCheck:
    """Second validation layer: reject structurally bad data, skip unusable titles (F2)."""
    n = len(snap.biblionumbers)
    for name in ("new_holds", "checkouts", "active_holds"):
        arr = getattr(snap, name)
        if arr.shape[0] != n:
            raise ValidationError(f"{name} has {arr.shape[0]} rows for {n} titles")
        if not np.issubdtype(arr.dtype, np.integer):
            raise ValidationError(f"{name} must hold whole numbers")
        if (arr < 0).any():
            raise ValidationError(f"{name} contains negative counts")
    if snap.n_weeks < 1:
        raise ValidationError("snapshot has no complete week")
    keep = np.ones(n, dtype=bool)
    skipped = {}
    for k, bib in enumerate(snap.biblionumbers):
        if snap.itypes[k] is None:
            keep[k], skipped[int(bib)] = False, "missing item type"
        elif snap.first_week[k] >= snap.n_weeks:
            keep[k], skipped[int(bib)] = False, "no history yet"
    return InputCheck(keep, skipped)


def check_output(result: ForecastResult, snap: Snapshot, horizon: int, max_factor: float):
    """Return a boolean array: True where the provider's rows are usable (F3, F4)."""
    expected = (len(snap.biblionumbers), horizon)
    for name in ("median", "low", "high"):
        arr = getattr(result, name)
        if not isinstance(arr, np.ndarray) or arr.shape != expected:
            return np.zeros(expected[0], dtype=bool)
    stacked = np.stack([result.low, result.median, result.high])
    finite = np.isfinite(stacked).all(axis=(0, 2))
    ordered = ((result.low <= result.median) & (result.median <= result.high)).all(axis=1)
    non_negative = (stacked >= 0).all(axis=(0, 2))
    ceiling = max_factor * (snap.new_holds.max(axis=1, initial=0) + 1)
    plausible = (np.nan_to_num(result.high, nan=np.inf) <= ceiling[:, None]).all(axis=1)
    return finite & ordered & non_negative & plausible


def clean_reason(text: str | None) -> str | None:
    """Strip tags and control characters and cap the length of a free text reason."""
    if text is None:
        return None
    text = TAG.sub("", text)
    text = "".join(ch for ch in text if ch.isprintable())
    text = html.escape(text.strip(), quote=True)
    if len(text) > MAX_REASON:
        raise ValidationError(f"reason is longer than {MAX_REASON} characters")
    return text or None
