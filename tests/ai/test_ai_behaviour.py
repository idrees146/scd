"""Group F: AI specific behaviour (TC-26 to TC-30). Uses a real LightGBM model."""

import numpy as np
import pytest

from holddemand.ai import lightgbm_provider as lgbm
from holddemand.ai.lightgbm_provider import LightGBMProvider
from holddemand.rules.validator import check_snapshot
from holddemand.service.nightly import run_nightly

pytestmark = pytest.mark.slow


def test_tc26_same_input_same_output_ten_runs(sim):
    _, snap, models = sim
    provider = LightGBMProvider("unused", models)
    base = snap.upto(148)
    runs = [provider.forecast(base, 8).median for _ in range(10)]
    distinct = {r.tobytes() for r in runs}
    print(f"\nTC-26 distinct outputs over 10 runs: {len(distinct)}")
    assert len(distinct) == 1


def test_tc26b_retraining_with_other_seeds_varies_little(sim):
    _, snap, models = sim
    base = snap.upto(148)
    m2 = lgbm.train(base, 8, seed=2)
    a, b = lgbm.predict(models, base, 8)["median"], lgbm.predict(m2, base, 8)["median"]
    diff = np.abs(a - b)
    print(f"\nTC-26b seed 1 vs seed 2: mean abs diff {diff.mean():.3f}, max {diff.max():.3f}")
    assert diff.mean() < 0.15


def test_tc27_small_input_change_small_output_change(sim):
    _, snap, models = sim
    base = snap.upto(148)
    k = int(np.argmax(base.new_holds[:, -26:].sum(axis=1)))  # a busy title
    changed = snap.upto(148)
    changed.new_holds = base.new_holds.copy()
    changed.new_holds[k, -10] += 1  # one extra hold ten weeks ago
    a = lgbm.predict(models, base, 8)["median"][k]
    b = lgbm.predict(models, changed, 8)["median"][k]
    others = np.delete(np.arange(len(base.biblionumbers)), k)
    print(f"\nTC-27 title {base.biblionumbers[k]} max change per week {np.abs(a - b).max():.3f}")
    assert np.abs(a - b).max() < 1.0
    same = lgbm.predict(models, changed, 8)["median"][others]
    assert np.allclose(same, lgbm.predict(models, base, 8)["median"][others])


def test_tc28_boundary_and_rare_inputs(sim, settings):
    conn, snap, models = sim
    odd = snap.upto(148)
    odd.new_holds = odd.new_holds.copy()
    odd.new_holds[0, -1] = 500  # extreme spike
    odd.first_week = odd.first_week.copy()
    odd.first_week[1] = 147  # one week of history
    res = LightGBMProvider("unused", models).forecast(odd, 8)
    assert np.isfinite(res.median).all() and (res.median >= 0).all()
    check = check_snapshot(odd)
    assert check.keep[1]


def test_tc30_empty_dataset_uses_traditional_path(settings, tmp_path):
    from holddemand.data.db import connect, create_schema
    conn = connect(tmp_path / "empty.db")
    create_schema(conn)
    run_id = run_nightly(conn, settings, LightGBMProvider(tmp_path / "none"))
    row = conn.execute("SELECT status, titles_processed, provider_used FROM hd_run_log "
                       "WHERE run_id=?", (run_id,)).fetchone()
    conn.close()
    assert row["titles_processed"] == 0 and row["provider_used"] == "sba"
