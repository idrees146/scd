"""Group I: evaluation harness (TC-38, TC-39) on a small simulated library."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))
pytestmark = pytest.mark.slow


def small_run(sim, settings):
    import backtest
    conn, snap, _ = sim
    labels = ["x"] * len(snap.biblionumbers)
    return backtest.run_backtest(snap, labels, [140], [1], 8, settings)


def test_tc38_same_cases_for_both_methods(sim, settings):
    res = small_run(sim, settings)
    f = res["seeds"]["1"]["forecast"]
    assert f["n_title_weeks"] > 0
    assert f["mae_sba"] > 0 and f["mae_lgbm"] > 0
    assert set(res["seeds"]["1"]["flags"]) >= {"M0", "M1", "M2", "M3"}


def test_tc39_reproducible_with_same_seed(sim, settings):
    a = small_run(sim, settings)["seeds"]["1"]["forecast"]
    b = small_run(sim, settings)["seeds"]["1"]["forecast"]
    assert a["mae_lgbm"] == b["mae_lgbm"] and a["mae_sba"] == b["mae_sba"]
