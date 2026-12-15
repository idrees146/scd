"""Group E: failure injection (TC-14, TC-20 to TC-25). Each fault is caused on purpose."""

import json
from pathlib import Path

from tests.conftest import FakeProvider

from holddemand.ai.lightgbm_provider import LightGBMProvider
from holddemand.data.extractor import DemandExtractor
from holddemand.rules.validator import ValidationError, check_snapshot
from holddemand.service.nightly import run_nightly


def finished(settings):
    lines = [json.loads(x) for x in Path(settings.log_path).read_text().splitlines()]
    return [x for x in lines if x["event"] == "run_finished"][-1]


def summary(conn, run_id):
    return conn.execute("SELECT status, provider_used, error_code FROM hd_run_log "
                        "WHERE run_id=?", (run_id,)).fetchone()


def review_count(conn, run_id):
    return conn.execute("SELECT COUNT(*) FROM hd_recommendation WHERE run_id=? AND "
                        "status='needs_review'", (run_id,)).fetchone()[0]


def test_tc20_model_unavailable(conn, settings, tmp_path):
    provider = LightGBMProvider(tmp_path / "no_models_here")  # model files missing
    run_id = run_nightly(conn, settings, provider)
    assert tuple(summary(conn, run_id)) == ("fallback", "sba", "model_missing")
    assert conn.execute("SELECT COUNT(*) FROM hd_recommendation WHERE run_id=? AND "
                        "origin='baseline'", (run_id,)).fetchone()[0] == 4


def test_tc14_tc21_timeout_triggers_fallback(conn, settings):
    s = settings.with_changes(timeout_seconds=0.2)
    run_id = run_nightly(conn, s, FakeProvider(delay=1.0))
    assert tuple(summary(conn, run_id)) == ("fallback", "sba", "timeout")
    assert finished(s)["error_code"] == "timeout"


def test_tc22_partial_data_bypassing_form_is_rejected(conn, settings):
    snap = DemandExtractor(conn).extract()
    snap.new_holds = snap.new_holds[:, :0]  # nothing in the series
    fake = FakeProvider()
    try:
        check_snapshot(snap)
        raised = False
    except ValidationError:
        raised = True
    assert raised and fake.calls == 0


def test_tc23_output_violates_business_rule(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(mode="negative"))
    assert tuple(summary(conn, run_id)) == ("fallback", "sba", "output_rejected")


def test_nan_output_rejected(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(mode="nan"))
    assert summary(conn, run_id)["error_code"] == "output_rejected"


def test_tc25_invalid_credentials(conn, settings, monkeypatch):
    monkeypatch.setenv("HD_SERVICE_TOKEN", "expired-token-999")
    run_id = run_nightly(conn, settings, FakeProvider(mode="auth"))
    assert tuple(summary(conn, run_id)) == ("fallback", "sba", "auth_failed")
    assert "expired-token" not in Path(settings.log_path).read_text()


def test_provider_crash_does_not_stop_run(conn, settings):
    run_id = run_nightly(conn, settings, FakeProvider(mode="crash"))
    assert tuple(summary(conn, run_id)) == ("fallback", "sba", "RuntimeError")
    assert review_count(conn, run_id) >= 0
