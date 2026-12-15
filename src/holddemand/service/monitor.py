"""Accuracy monitor and the AI-01 gate."""

from __future__ import annotations

import sqlite3

from holddemand.data.db import store_data
from holddemand.service import audit

GATE = 0.10
WEEKS_WORSE = 4


def passes_gate(mae_model: float, mae_baseline: float, gate: float = GATE) -> bool:
    """AI-01: the model must be at least 10% better than SBA."""
    return mae_model <= (1 - gate) * mae_baseline


def enforce(conn: sqlite3.Connection) -> str:
    """Switch the provider to SBA if the model failed the AI01 gate in the last 4 checked runs.

    D-02 fix: the first version switched only when the model was worse than SBA, so a model
    that was just 1% to 9% better stayed active, which AI01 does not allow.
    """
    rows = conn.execute(
        "SELECT mae_model, mae_baseline FROM hd_run_log WHERE mae_model IS NOT NULL "
        "ORDER BY run_id DESC LIMIT ?", (WEEKS_WORSE,)
    ).fetchall()
    if len(rows) == WEEKS_WORSE and not any(
        passes_gate(r["mae_model"], r["mae_baseline"]) for r in rows
    ):
        store_data(conn, {"provider": "sba"})
        audit.event("provider_switched", to="sba", reason="model failed the AI01 gate in 4 runs")
        return "sba"
    return "unchanged"


def score_run(conn: sqlite3.Connection, run_id: int, actual, run_end_week: int) -> tuple:
    """Compare a past run's forecasts with weeks that are now known; store both MAE values.

    actual is a Snapshot extracted today; run_end_week is the end_week the run used.
    """
    pos = {int(b): k for k, b in enumerate(actual.biblionumbers)}
    rows = conn.execute(
        "SELECT biblionumber, week_ahead, median, baseline_sba FROM hd_forecast WHERE run_id=?",
        (run_id,),
    ).fetchall()
    err_m, err_b = [], []
    for r in rows:
        week = run_end_week + r["week_ahead"] - 1
        if week < actual.n_weeks and r["biblionumber"] in pos:
            y = actual.new_holds[pos[r["biblionumber"]], week]
            err_m.append(abs(r["median"] - y))
            err_b.append(abs(r["baseline_sba"] - y))
    if not err_m:
        return None, None
    mae_m, mae_b = sum(err_m) / len(err_m), sum(err_b) / len(err_b)
    conn.execute("UPDATE hd_run_log SET mae_model=?, mae_baseline=? WHERE run_id=?",
                 (mae_m, mae_b, run_id))
    conn.commit()
    return mae_m, mae_b
