"""Assignment 4 new tests for the changed code (V2 Poisson mean model), TC-40 to TC-46."""

import time

import numpy as np
import pytest

from holddemand.ai import lightgbm_provider as lgbm
from holddemand.ai.lightgbm_provider import LightGBMProvider, QuantileModels
from holddemand.data.extractor import DemandExtractor
from holddemand.rules.validator import ValidationError, check_snapshot
from holddemand.service.nightly import run_nightly


class StubBooster:
    """Stands in for a trained booster: returns a fixed value, optionally after a delay."""

    def __init__(self, value, delay=0.0):
        self.value, self.delay = value, delay

    def predict(self, x):
        if self.delay:
            time.sleep(self.delay)
        return np.full(len(x), self.value, dtype=float)


def stub_models(low, median, high, delay=0.0):
    return QuantileModels({"low": StubBooster(low), "median": StubBooster(median, delay),
                           "high": StubBooster(high)}, "stub-v2")


def run_status(conn, run_id):
    return tuple(conn.execute("SELECT status, provider_used, error_code FROM hd_run_log "
                              "WHERE run_id=?", (run_id,)).fetchone())


@pytest.mark.slow
def test_tc40_boundary_horizon_and_one_week_history(sim):
    """Boundary: horizon at both FR01 limits (4 and 12) and a title with one week of history."""
    _, snap, models = sim
    base = snap.upto(148)
    base.first_week = base.first_week.copy()
    base.first_week[0] = 147  # one week of history
    for horizon in (4, 12):
        q = lgbm.predict(models, base, horizon)
        assert q["median"].shape == (len(base.biblionumbers), horizon)
        assert np.isfinite(q["median"]).all() and (q["median"] >= 0).all()
        assert (q["low"] <= q["median"]).all() and (q["median"] <= q["high"]).all()
    print(f"\nTC-40 one week title, horizon 12: mean {q['median'][0].round(2).tolist()}")


def test_tc41_invalid_input_rejected_before_the_model(conn, settings):
    """Invalid input: a negative weekly count is rejected and the model is never called."""
    snap = DemandExtractor(conn).extract()
    snap.new_holds = snap.new_holds.copy()
    snap.new_holds[0, 5] = -1
    with pytest.raises(ValidationError):
        check_snapshot(snap)


def test_tc42_malformed_mean_output_falls_back(conn, settings):
    """Wrong AI output: the mean model returns NaN, so every row is rejected and SBA is used."""
    provider = LightGBMProvider("unused", stub_models(0.0, float("nan"), 2.0))
    run_id = run_nightly(conn, settings, provider)
    assert run_status(conn, run_id) == ("fallback", "sba", "output_rejected")


def test_tc43_slow_mean_model_times_out_and_falls_back(conn, settings):
    """AI failure: the mean model is slower than the time limit, so the run uses SBA."""
    s = settings.with_changes(timeout_seconds=0.2)
    provider = LightGBMProvider("unused", stub_models(0.0, 1.0, 2.0, delay=0.5))
    run_id = run_nightly(conn, s, provider)
    assert run_status(conn, run_id) == ("fallback", "sba", "timeout")


def test_tc44_mean_is_kept_as_centre_and_range_widened(conn):
    """Changed ordering rule: a mean above the 90% quantile stays the centre; high is raised."""
    snap = DemandExtractor(conn).extract()
    q = lgbm.predict(stub_models(0.0, 0.4, 0.0), snap, 8)
    assert np.allclose(q["median"], 0.4) and np.allclose(q["high"], 0.4)
    assert np.allclose(q["low"], 0.0)
    crossed = lgbm.predict(stub_models(3.0, 2.0, 1.0), snap, 8)  # low and high crossed
    assert np.allclose(crossed["low"], 1.0) and np.allclose(crossed["high"], 3.0)
    assert np.allclose(crossed["median"], 2.0)


@pytest.mark.slow
def test_tc45_bias_smaller_than_the_median_model(sim, monkeypatch):
    """R12 regression: on held out weeks 148 to 155 the V2 bias is under half of V1's."""
    _, snap, models = sim
    base, actual = snap.upto(148), snap.new_holds[:, 148:156]
    keep = check_snapshot(base).keep
    v2 = lgbm.predict(models, base, 8)["median"][keep]
    monkeypatch.setitem(lgbm.QUANTILES, "median", 0.5)  # V1 setting: median quantile
    v1 = lgbm.predict(lgbm.train(base, 8, seed=1), base, 8)["median"][keep]
    bias_v1, bias_v2 = (v1 - actual[keep]).mean(), (v2 - actual[keep]).mean()
    print(f"\nTC-45 bias per title week: V1 {bias_v1:+.3f}, V2 {bias_v2:+.3f}")
    assert abs(bias_v2) < 0.5 * abs(bias_v1)


@pytest.mark.slow
def test_tc46_same_seed_same_mean_model(sim):
    """Consistency of the new objective: two trainings with seed 1 give identical forecasts."""
    _, snap, models = sim
    base = snap.upto(148)
    again = lgbm.train(base, 8, seed=1)
    a, b = lgbm.predict(models, base, 8)["median"], lgbm.predict(again, base, 8)["median"]
    print(f"\nTC-46 largest difference between two trainings: {np.abs(a - b).max():.6f}")
    assert np.array_equal(a, b)


@pytest.mark.slow
def test_tc47_model_saved_by_v1_is_not_used_silently(sim, conn, settings, tmp_path, monkeypatch):
    """Upgrade path: a model folder saved by V1 (median quantile) must not pass as a V2 model.

    The nightly run must fall back to SBA with error model_outdated until the model is retrained.
    """
    _, snap, _ = sim
    with monkeypatch.context() as m:
        m.setitem(lgbm.QUANTILES, "median", 0.5)  # how V1 trained its central model
        lgbm.train(snap.upto(148), 8, seed=1, version="lgbm-w148-s1").save(tmp_path / "v1")
    run_id = run_nightly(conn, settings, LightGBMProvider(tmp_path / "v1"))
    assert run_status(conn, run_id) == ("fallback", "sba", "model_outdated")
