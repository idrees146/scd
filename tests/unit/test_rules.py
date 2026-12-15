"""Group B and threshold tests for RecommendationRules (TC-06, TC-12, TC-13, TC-29)."""

import numpy as np
import pytest

from holddemand.rules.recommendation import (
    RuleInput,
    copies_needed,
    is_uncertain,
    peak_queue,
    recommend,
)


def rule_input(median, width, history=52, active=0, holdable=2, pending=0, itype="BOOK"):
    med = np.asarray(median, dtype=float)
    # low = median, high = median + width, so the width is exact (no clipping at zero)
    return RuleInput(1, itype, active, holdable, pending, history, med, med, med + width, "ai")


@pytest.mark.parametrize("peak,target,holdable,pending,expected", [
    (0, 3, 2, 0, 0), (6, 3, 2, 0, 0), (7, 3, 2, 0, 1), (9, 3, 1, 0, 2), (9, 3, 1, 1, 1),
    (30, 3, 2, 0, 8), (30, 3, 2, 20, 0), (5.0, 2.5, 0, 0, 2), (12, 2, 3, 1, 2), (1, 3, 0, 0, 1),
])
def test_copies_formula_table(peak, target, holdable, pending, expected):  # FR-02
    assert copies_needed(peak, target, holdable, pending) == expected


def test_peak_queue_serves_one_hold_per_copy_per_loan():
    assert peak_queue(6, np.array([0, 0, 0]), holdable=3, loan_weeks=3) == 6
    assert peak_queue(0, np.array([4, 4]), holdable=3, loan_weeks=3) == 6
    assert peak_queue(2, np.array([0, 0, 0, 0]), holdable=3, loan_weeks=3) == 2


def test_tc06_same_input_same_output(settings):
    r = rule_input([2, 3, 4, 5, 5, 4, 3, 2], width=2, active=5)
    outputs = {recommend(r, settings) for _ in range(10)}
    assert len(outputs) == 1


def test_target_per_item_type(settings):  # FR-03
    book = recommend(rule_input([4] * 8, 1, active=10, itype="BOOK"), settings)
    text = recommend(rule_input([4] * 8, 1, active=10, itype="TEXTBOOK"), settings)
    assert book.target_ratio == 3.0 and text.target_ratio == 2.0
    assert text.copies_recommended > book.copies_recommended


def test_tc12_narrow_range_is_accepted(settings):
    # per week limit = 2 * 1.0 + 2 = 4.0; width 3.95 is just inside
    rec = recommend(rule_input([1.0] * 8, width=3.95), settings)
    assert rec.status == "ok"


def test_tc13_wide_range_goes_to_review(settings):
    rec = recommend(rule_input([1.0] * 8, width=4.05), settings)
    assert rec.status == "needs_review" and rec.reason == "wide forecast range"


def test_tc29_exactly_at_threshold_is_accepted_every_time(settings):
    results = {recommend(rule_input([1.0] * 8, width=4.0), settings).status for _ in range(5)}
    assert results == {"ok"}  # documented rule: wider than the limit, so equal is accepted


def test_low_demand_title_with_normal_spread_is_not_flagged(settings):
    # Typical quiet title: median 0.3 per week, 80% range 0 to 2 every week.
    med = np.full(8, 0.3)
    r = RuleInput(1, "BOOK", 0, 1, 0, 100, med, np.zeros(8), np.full(8, 2.0), "ai")
    assert not is_uncertain(r, 2.0, 2.0)


def test_short_history_needs_review(settings):
    rec = recommend(rule_input([1] * 8, 1, history=5), settings)
    assert rec.status == "needs_review" and "5 weeks" in rec.reason


def test_blocked_when_no_loanable_copy(settings):
    rec = recommend(rule_input([5] * 8, 1, active=20, holdable=0), settings)
    assert rec.status == "blocked" and rec.copies_recommended == 0


def test_blocked_above_per_title_limit(settings):
    rec = recommend(rule_input([20] * 8, 1, active=60, holdable=1), settings)
    assert rec.status == "blocked"
