"""Groups B, C and D: integration of extractor, provider, rules, storage and review."""

import json
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import FakeProvider

from holddemand.ai.registry import make_provider
from holddemand.ai.sba import SBAProvider
from holddemand.data.koha_report import hold_ratios
from holddemand.service import review
from holddemand.service.nightly import run_nightly


def run_row(conn, run_id):
    return conn.execute("SELECT * FROM hd_run_log WHERE run_id=?", (run_id,)).fetchone()


def test_tc07_output_breaking_rule_is_blocked_and_fallback_used(conn, settings):
    # 1 bad title out of 4 is 25%; allow up to 50% so only that title falls back
    s = settings.with_changes(max_rejected_share=0.5)
    run_id = run_nightly(conn, s, FakeProvider(mode="huge_one"))
    row = run_row(conn, run_id)
    assert row["status"] == "partial"
    first = conn.execute("SELECT origin FROM hd_recommendation WHERE run_id=? "
                         "ORDER BY biblionumber LIMIT 1", (run_id,)).fetchone()
    assert first["origin"] == "baseline"
    log = Path(settings.log_path).read_text()
    assert '"event": "output_rejected"' in log


def test_tc08_workflow_runs_with_ai_flag_off(conn, settings):
    s = settings.with_changes(ai_enabled=False)
    assert isinstance(make_provider(s), SBAProvider)
    run_id = run_nightly(conn, s)
    assert run_row(conn, run_id)["provider_used"] == "sba"
    assert hold_ratios(conn)  # the traditional report still works


def test_tc09_result_object_has_required_fields(conn, settings):
    from holddemand.data.extractor import DemandExtractor
    snap = DemandExtractor(conn).extract()
    res = FakeProvider().forecast(snap, settings.horizon_weeks)
    for field in ("median", "low", "high", "model_version", "latency_ms", "provider"):
        assert hasattr(res, field)
    assert res.median.shape == (len(snap.biblionumbers), settings.horizon_weeks)


def test_tc10_provider_swapped_by_configuration_only(conn, settings, tmp_path):
    from holddemand.config import settings as cfg
    from holddemand.data.db import retrieve_data, store_data
    store_data(conn, {"provider": "sba"})
    s = cfg.load(db_overrides=retrieve_data(conn)).with_changes(
        db_path=":memory:", log_path=settings.log_path)
    run_id = run_nightly(conn, s)
    assert run_row(conn, run_id)["provider_used"] == "sba"
    assert '"model_version": "sba-alpha0.1"' in Path(settings.log_path).read_text()


def test_tc11_malformed_response_handled(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(mode="malformed"))
    row = run_row(conn, run_id)
    assert row["status"] == "fallback" and row["error_code"] == "output_rejected"


def test_tc16_result_stored_with_metadata(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(value=2.0))
    f = conn.execute("SELECT * FROM hd_forecast WHERE run_id=? AND biblionumber=1 "
                     "AND week_ahead=1", (run_id,)).fetchone()
    assert f["median"] == 2.0 and f["provider"] == "fake" and f["baseline_sba"] >= 0
    assert run_row(conn, run_id)["finished_at"] is not None


def test_tc17_log_is_complete_and_safe(conn, settings):
    run_nightly(conn, settings, FakeProvider())
    lines = [json.loads(x) for x in Path(settings.log_path).read_text().splitlines()]
    fin = [x for x in lines if x["event"] == "run_finished"][0]
    for key in ("run_id", "provider", "model_version", "provider_latency_ms", "status"):
        assert key in fin
    text = Path(settings.log_path).read_text()
    for secret in ("secret.patron@example.org", "23000010", "Secret"):
        assert secret not in text


def test_tc18_review_decisions_saved_as_feedback(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(value=3.0))
    ids = [r[0] for r in conn.execute(
        "SELECT recommendation_id FROM hd_recommendation WHERE run_id=? AND status='ok'",
        (run_id,))]
    review.decide(conn, ids[0], 1, "accepted")
    review.decide(conn, ids[1], 1, "changed", quantity=2, reason="Course list says 2")
    rows = conn.execute("SELECT * FROM hd_review ORDER BY review_id").fetchall()
    assert [r["action"] for r in rows] == ["accepted", "changed"]
    assert rows[1]["quantity"] == 2 and rows[1]["reviewer"] == 1


def test_fr06_review_never_creates_an_order(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(value=3.0))
    before = conn.execute("SELECT COUNT(*) FROM aqorders").fetchone()[0]
    rid = conn.execute("SELECT recommendation_id FROM hd_recommendation WHERE run_id=? "
                       "AND status='ok' LIMIT 1", (run_id,)).fetchone()[0]
    out = review.decide(conn, rid, 1, "accepted")
    assert "neworderempty.pl" in out["next"]
    assert conn.execute("SELECT COUNT(*) FROM aqorders").fetchone()[0] == before


def test_needs_review_cannot_be_accepted_unchanged(conn, settings):
    from holddemand.rules.validator import ValidationError
    run_id = run_nightly(conn, settings, FakeProvider(value=1.0, width=9.0))
    rid = conn.execute("SELECT recommendation_id FROM hd_recommendation WHERE run_id=? "
                       "AND status='needs_review' LIMIT 1", (run_id,)).fetchone()[0]
    with pytest.raises(ValidationError, match="needs_review"):
        review.decide(conn, rid, 1, "accepted")
    assert review.decide(conn, rid, 1, "accepted", confirmed=True)["action"] == "accepted"


def test_tc19_core_tables_unchanged_by_run(conn, settings):
    tables = ("biblio", "items", "reserves", "old_reserves", "old_issues", "aqorders")

    def dump():
        return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall() for t in tables}

    before = [[tuple(r) for r in rows] for rows in dump().values()]
    run_nightly(conn, settings, FakeProvider())
    after = [[tuple(r) for r in rows] for rows in dump().values()]
    assert before == after


def test_tc34_access_control(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider())
    rid = conn.execute("SELECT MIN(recommendation_id) FROM hd_recommendation WHERE run_id=?",
                       (run_id,)).fetchone()[0]
    with pytest.raises(review.PermissionDeniedError):
        review.decide(conn, rid, 2, "rejected", reason="not mine")
    assert '"event": "access_denied"' in Path(settings.log_path).read_text()


def test_blocked_title_can_only_be_rejected(conn, settings):
    from holddemand.rules.validator import ValidationError
    run_id = run_nightly(conn, settings, FakeProvider())
    rid = conn.execute("SELECT recommendation_id FROM hd_recommendation WHERE run_id=? "
                       "AND biblionumber=5", (run_id,)).fetchone()[0]
    with pytest.raises(ValidationError, match="blocked"):
        review.decide(conn, rid, 1, "accepted", confirmed=True)


def test_extractor_counts_match_tables(conn):
    from holddemand.data.extractor import DemandExtractor
    snap = DemandExtractor(conn).extract()
    total = conn.execute("SELECT (SELECT COUNT(*) FROM reserves) + "
                         "(SELECT COUNT(*) FROM old_reserves)").fetchone()[0]
    assert snap.new_holds.sum() == total
    k = list(snap.biblionumbers).index(3)
    assert snap.active_holds[k, -1] == 9
    assert snap.holdable[list(snap.biblionumbers).index(5)] == 0
    assert np.all(snap.active_holds >= 0)
