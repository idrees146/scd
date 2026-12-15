"""RecommendationRules: turn a forecast into a number of copies and a status (FR-02, AI-02).

Pure functions. No database, no network, no model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RuleInput:
    """Everything the rules need for one title."""

    biblionumber: int
    itype: str | None
    active_now: int
    holdable: int
    pending: int
    history_weeks: int
    median: np.ndarray
    low: np.ndarray
    high: np.ndarray
    origin: str


@dataclass(frozen=True)
class Recommendation:
    """One row of hd_recommendation."""

    biblionumber: int
    expected_queue: int
    queue_low: int
    queue_high: int
    target_ratio: float
    copies_recommended: int
    status: str
    reason: str
    origin: str


def peak_queue(active_now: int, weekly_new: np.ndarray, holdable: int, loan_weeks: int) -> float:
    """Simulate the queue week by week: new holds join, each copy serves one hold per loan."""
    served = holdable / loan_weeks
    queue = peak = float(active_now)
    for new in weekly_new:
        queue = max(0.0, queue + float(new) - served)
        peak = max(peak, queue)
    return peak


def copies_needed(peak: float, target: float, holdable: int, pending: int) -> int:
    """FR-02: ceil(peak expected queue / target ratio) minus holdable minus pending, at least 0."""
    return max(0, math.ceil(round(peak / target, 9)) - holdable - pending)


def is_uncertain(r: RuleInput, width_factor: float, width_offset: float) -> bool:
    """AI-02: in any week, the 80% range is wider than width_factor times the median plus offset.

    D-01 fix: the first version compared totals over the whole horizon, which added the
    offset only once and flagged 88% of titles in run 1.
    """
    width = r.high - r.low
    return bool((width > width_factor * r.median + width_offset + 1e-9).any())


def recommend(r: RuleInput, s) -> Recommendation:
    """Apply the fixed rules for one title. s is the Settings object."""
    target = s.target_for(r.itype)
    peak = peak_queue(r.active_now, r.median, r.holdable, s.loan_weeks)
    low = peak_queue(r.active_now, r.low, r.holdable, s.loan_weeks)
    high = peak_queue(r.active_now, r.high, r.holdable, s.loan_weeks)
    copies = copies_needed(peak, target, r.holdable, r.pending)
    status, reason = "ok", "forecast within normal range"
    if r.holdable == 0:
        status, reason, copies = "blocked", "no loanable copy: title withdrawn or not for loan", 0
    elif copies > s.max_copies_per_title:
        status, reason = "blocked", f"more than {s.max_copies_per_title} copies for one title"
    elif r.history_weeks < s.min_history_weeks:
        status, reason = "needs_review", f"only {r.history_weeks} weeks of history"
    elif is_uncertain(r, s.width_factor, s.width_offset):
        status, reason = "needs_review", "wide forecast range"
    return Recommendation(
        r.biblionumber, round(peak), round(low), round(high), target,
        copies, status, reason, r.origin,
    )
