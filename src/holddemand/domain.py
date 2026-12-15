"""Plain data objects shared by every layer. No database, model or network code here."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Snapshot:
    """Weekly counts per title up to the last complete week (the AI input).

    Arrays have shape (n_titles, n_weeks). There is no patron data in this object (AI-03).
    """

    biblionumbers: np.ndarray
    itypes: list[str | None]
    holdable: np.ndarray
    pending: np.ndarray
    first_week: np.ndarray
    new_holds: np.ndarray
    checkouts: np.ndarray
    active_holds: np.ndarray

    @property
    def n_weeks(self) -> int:
        """Number of weeks of history in the snapshot."""
        return int(self.new_holds.shape[1])

    def history_weeks(self) -> np.ndarray:
        """Weeks of history per title, counted from its first week in the catalogue."""
        return self.n_weeks - self.first_week

    def subset(self, mask: np.ndarray) -> Snapshot:
        """Return a snapshot with only the titles where mask is True."""
        return Snapshot(
            self.biblionumbers[mask], [t for t, m in zip(self.itypes, mask, strict=True) if m],
            self.holdable[mask], self.pending[mask], self.first_week[mask],
            self.new_holds[mask], self.checkouts[mask], self.active_holds[mask],
        )

    def upto(self, week: int) -> Snapshot:
        """Return the snapshot as it would have looked at the end of week (for back-tests)."""
        return Snapshot(
            self.biblionumbers, self.itypes, self.holdable, self.pending,
            np.minimum(self.first_week, week), self.new_holds[:, :week],
            self.checkouts[:, :week], self.active_holds[:, :week],
        )


@dataclass
class ForecastResult:
    """What any ForecastProvider returns: arrays of shape (n_titles, horizon)."""

    median: np.ndarray
    low: np.ndarray
    high: np.ndarray
    provider: str
    model_version: str
    latency_ms: float = 0.0
    notes: dict = field(default_factory=dict)


class ProviderError(RuntimeError):
    """A provider could not produce a forecast (model missing, bad output, timeout)."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code
