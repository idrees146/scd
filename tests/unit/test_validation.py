"""Group A: input validation (TC-01 to TC-05)."""

import numpy as np
import pytest

from holddemand.data.extractor import DemandExtractor
from holddemand.rules.validator import ValidationError, check_snapshot, clean_reason


def test_tc01_valid_snapshot_passes(conn):
    snap = DemandExtractor(conn).extract()
    check = check_snapshot(snap)
    assert check.keep.sum() == 4  # all except the title with no item type


def test_tc02_missing_required_field_is_skipped_with_reason(conn):
    check = check_snapshot(DemandExtractor(conn).extract())
    assert check.skipped == {4: "missing item type"}


def test_tc03_wrong_type_is_rejected(conn):
    snap = DemandExtractor(conn).extract()
    snap.new_holds = snap.new_holds.astype(float) + 0.5
    with pytest.raises(ValidationError, match="whole numbers"):
        check_snapshot(snap)


def test_tc04_out_of_range_values_rejected_boundaries_accepted(conn):
    snap = DemandExtractor(conn).extract()
    snap.new_holds[0, 0] = 0  # boundary value accepted
    check_snapshot(snap)
    snap.new_holds[0, 0] = -1
    with pytest.raises(ValidationError, match="negative"):
        check_snapshot(snap)


def test_tc04_review_quantity_bounds(conn, settings):
    from tests.conftest import FakeProvider

    from holddemand.service import review
    from holddemand.service.nightly import run_nightly
    run_nightly(conn, settings, FakeProvider())
    rid = conn.execute("SELECT recommendation_id FROM hd_recommendation "
                       "WHERE status != 'blocked' LIMIT 1").fetchone()[0]
    for bad in (-1, 51):
        with pytest.raises(ValidationError):
            review.decide(conn, rid, 1, "changed", quantity=bad)
    for ok in (0, 50):
        assert review.decide(conn, rid, 1, "changed", quantity=ok)["quantity"] == ok


def test_tc05_unsafe_and_oversized_text():
    assert clean_reason("<script>alert(1)</script>Too old") == "alert(1)Too old"
    assert "<" not in clean_reason("a <b>bold</b> & \x00 reason")
    with pytest.raises(ValidationError, match="longer"):
        clean_reason("x" * 300)


def test_row_count_mismatch_is_rejected(conn):
    snap = DemandExtractor(conn).extract()
    snap.checkouts = np.zeros((2, snap.n_weeks), dtype=int)
    with pytest.raises(ValidationError, match="rows"):
        check_snapshot(snap)
