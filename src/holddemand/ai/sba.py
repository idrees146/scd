"""Syntetos and Boylan Approximation (SBA) of Croston's method: baseline and fallback."""

from __future__ import annotations

import time

import numpy as np
from scipy.stats import poisson

from holddemand.domain import ForecastResult, Snapshot

ALPHA = 0.1


def sba_path(y: np.ndarray, first_week: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Return SBA forecasts for every title made at the end of every week.

    Result has shape (n_titles, n_weeks + 1); column t is the forecast made with weeks 0 to t-1.
    """
    n, t_max = y.shape
    size = np.zeros(n)  # smoothed size of non zero demand
    gap = np.ones(n)  # smoothed interval between non zero demands
    since = np.ones(n)  # weeks since the last non zero demand
    seen = np.zeros(n, dtype=bool)
    out = np.zeros((n, t_max + 1))
    for t in range(t_max):
        live = t >= first_week
        hit = live & (y[:, t] > 0)
        first_hit = hit & ~seen
        size[first_hit], gap[first_hit] = y[first_hit, t], since[first_hit]
        upd = hit & seen
        size[upd] += alpha * (y[upd, t] - size[upd])
        gap[upd] += alpha * (since[upd] - gap[upd])
        seen |= hit
        since = np.where(hit, 1, since + live)
        out[:, t + 1] = np.where(seen, (1 - alpha / 2) * size / gap, 0.0)
    return out


def poisson_range(mean: np.ndarray, level: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Return the central range of a Poisson count with the given mean."""
    tail = (1 - level) / 2
    return poisson.ppf(tail, mean), poisson.ppf(1 - tail, mean)


class SBAProvider:
    """The traditional statistical method. Pure function, no model file, no network."""

    name = "sba"
    model_version = "sba-alpha0.1"

    def forecast(self, snapshot: Snapshot, horizon: int) -> ForecastResult:
        """Forecast a flat weekly rate per title, with a Poisson 80% range."""
        started = time.perf_counter()
        rate = sba_path(snapshot.new_holds, snapshot.first_week)[:, -1]
        median = np.repeat(rate[:, None], horizon, axis=1)
        low, high = poisson_range(median)
        return ForecastResult(
            median, low, high, self.name, self.model_version,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
