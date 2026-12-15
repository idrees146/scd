"""Feature building for the LightGBM global model (one row per title, origin and horizon)."""

from __future__ import annotations

import numpy as np

from holddemand.ai.sba import sba_path
from holddemand.data import calendar as cal
from holddemand.domain import Snapshot

ITYPES = ["BOOK", "TEXTBOOK", "NEWFIC", "DVD"]
FEATURES = [
    "lag1", "lag2", "lag3", "lag4", "lag8", "lag13", "lag52",
    "mean4", "mean13", "mean26", "nonzero26", "since_last", "age",
    "checkouts4", "active", "holdable", "itype", "h", "target_woy", "sba",
]


def _lag(y: np.ndarray, t: int, k: int) -> np.ndarray:
    return y[:, t - k].astype(float) if t - k >= 0 else np.full(y.shape[0], np.nan)


def _mean(y: np.ndarray, t: int, k: int) -> np.ndarray:
    return y[:, max(t - k, 0):t].mean(axis=1) if t > 0 else np.zeros(y.shape[0])


def _since_last(y: np.ndarray, t: int) -> np.ndarray:
    window = y[:, max(t - 52, 0):t] > 0
    any_hit = window.any(axis=1)
    last = window.shape[1] - 1 - np.argmax(window[:, ::-1], axis=1)
    return np.where(any_hit, window.shape[1] - last, 53).astype(float)


def matrix(snap: Snapshot, t: int, h: int, sba_t: np.ndarray) -> np.ndarray:
    """Return the feature matrix for forecasts made at the end of week t for week t+h."""
    y = snap.new_holds
    itype = np.array([ITYPES.index(i) if i in ITYPES else np.nan for i in snap.itypes])
    cols = [
        _lag(y, t, 1), _lag(y, t, 2), _lag(y, t, 3), _lag(y, t, 4),
        _lag(y, t, 8), _lag(y, t, 13), _lag(y, t, 52),
        _mean(y, t, 4), _mean(y, t, 13), _mean(y, t, 26),
        (y[:, max(t - 26, 0):t] > 0).mean(axis=1) if t > 0 else np.zeros(len(y)),
        _since_last(y, t),
        np.clip(t - snap.first_week, 0, 156).astype(float),
        _mean(snap.checkouts, t, 4),
        snap.active_holds[:, t - 1].astype(float) if t > 0 else np.zeros(len(y)),
        snap.holdable.astype(float),
        itype,
        np.full(len(y), float(h)),
        np.full(len(y), float(cal.week_start(t + h - 1).isocalendar()[1])),
        sba_t,
    ]
    return np.column_stack(cols)


def training_set(snap: Snapshot, horizon: int, first_origin: int = 26, step: int = 2):
    """Return X, y for all origins that have a known target, using only snapshot data."""
    sba = sba_path(snap.new_holds, snap.first_week)
    xs, ys = [], []
    for t in range(first_origin, snap.n_weeks, step):
        live = t > snap.first_week
        for h in range(1, horizon + 1):
            if t + h - 1 >= snap.n_weeks:
                break
            xs.append(matrix(snap, t, h, sba[:, t])[live])
            ys.append(snap.new_holds[live, t + h - 1])
    return np.vstack(xs), np.concatenate(ys).astype(float)
