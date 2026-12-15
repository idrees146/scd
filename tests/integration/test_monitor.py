"""AI01 gate and accuracy monitor (FR AI01, failure scenario F3)."""

from holddemand.data.db import retrieve_data
from holddemand.data.extractor import DemandExtractor
from holddemand.service import monitor
from holddemand.service.nightly import run_nightly
from tests.conftest import FakeProvider


def test_gate_rule():
    assert monitor.passes_gate(0.89, 1.0)
    assert monitor.passes_gate(0.90, 1.0)
    assert not monitor.passes_gate(0.95, 1.0)


def test_model_worse_than_baseline_for_four_runs_switches_to_sba(conn, settings):
    actual = DemandExtractor(conn).extract()
    for end_week in (140, 141, 142, 143):
        run_id = run_nightly(conn, settings, FakeProvider(value=9.0), end_week=end_week)
        mae_m, mae_b = monitor.score_run(conn, run_id, actual, end_week)
        assert mae_m > mae_b
    assert monitor.enforce(conn) == "sba"
    assert retrieve_data(conn)["provider"] == "sba"


class OracleProvider:
    """Knows the real future, so it is always better than SBA."""

    name = "oracle"

    def __init__(self, actual, end_week):
        self.actual, self.end_week = actual, end_week

    def forecast(self, snap, horizon):
        import numpy as np

        from holddemand.domain import ForecastResult
        rows = [list(self.actual.biblionumbers).index(b) for b in snap.biblionumbers]
        y = self.actual.new_holds[rows, self.end_week:self.end_week + horizon].astype(float)
        return ForecastResult(y, y, y + 0.5, self.name, "oracle-1")


def test_model_clearly_better_keeps_provider(conn, settings):
    actual = DemandExtractor(conn).extract()
    for end_week in (140, 141, 142, 143):
        run_id = run_nightly(conn, settings, OracleProvider(actual, end_week), end_week=end_week)
        monitor.score_run(conn, run_id, actual, end_week)
    assert monitor.enforce(conn) == "unchanged"


def test_ai01_model_only_5_percent_better_is_switched_off(conn):
    # AI01: LightGBM stays active only while its MAE is at least 10% lower than SBA.
    for _ in range(4):
        conn.execute("INSERT INTO hd_run_log (started_at, status, mae_model, mae_baseline) "
                     "VALUES ('2026-12-01', 'ok', 0.95, 1.0)")
    conn.commit()
    assert monitor.enforce(conn) == "sba"
