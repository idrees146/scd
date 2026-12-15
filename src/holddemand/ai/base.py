"""The ForecastProvider interface. Business code depends on this, never on LightGBM."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from holddemand.domain import ForecastResult, Snapshot


@runtime_checkable
class ForecastProvider(Protocol):
    """Anything that can forecast weekly new holds per title."""

    name: str

    def forecast(self, snapshot: Snapshot, horizon: int) -> ForecastResult:
        """Return median, low and high arrays of shape (n_titles, horizon) or raise ProviderError."""
        ...
