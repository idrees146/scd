"""The nightly job (cronjob_nightly in the Koha plugin): extract, forecast, check, store.

Refactored from one 100 line function into one small function per step (see the report,
Q2(b)). run_nightly now only reads as the list of steps.
"""

from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from holddemand.ai.base import ForecastProvider
from holddemand.ai.registry import make_provider
from holddemand.ai.sba import SBAProvider
from holddemand.config.settings import Settings
from holddemand.data import calendar as cal
from holddemand.data.extractor import DemandExtractor
from holddemand.domain import ForecastResult, ProviderError, Snapshot
from holddemand.rules import validator
from holddemand.rules.recommendation import Recommendation, RuleInput, recommend
from holddemand.service import audit


@dataclass
class Outcome:
    """Which forecast is used for each title and why."""

    result: ForecastResult
    baseline: ForecastResult
    use_ai: np.ndarray
    status: str = "ok"
    error_code: str | None = None


def now() -> str:
    """Return the current UTC time as text."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_nightly(conn: sqlite3.Connection, s: Settings, provider: ForecastProvider | None = None,
                end_week: int = cal.N_WEEKS) -> int:
    """Run one complete nightly operation and return its run_id."""
    started = time.perf_counter()
    run_id = start_run(conn)
    snap = extract_valid(conn, run_id, end_week)
    outcome = forecast_with_fallback(provider or make_provider(s), snap, s)
    check_output(outcome, snap, s, run_id)
    recs = build_recommendations(outcome, snap, s)
    store(conn, run_id, snap, outcome, recs, s.horizon_weeks)
    finish_run(conn, run_id, outcome, recs, (time.perf_counter() - started) * 1000)
    return run_id


def start_run(conn: sqlite3.Connection) -> int:
    """Insert the hd_run_log row with status running."""
    run_id = conn.execute(
        "INSERT INTO hd_run_log (started_at, status) VALUES (?, 'running')", (now(),)
    ).lastrowid
    conn.commit()
    return run_id


def extract_valid(conn: sqlite3.Connection, run_id: int, end_week: int) -> Snapshot:
    """Extract the snapshot and drop titles the validator skips (logged with the reason)."""
    snap = DemandExtractor(conn).extract(end_week)
    check = validator.check_snapshot(snap)
    for bib, why in check.skipped.items():
        audit.event("title_skipped", run_id=run_id, biblionumber=bib, reason=why)
    return snap.subset(check.keep)


def call_with_timeout(provider: ForecastProvider, snap: Snapshot, s: Settings) -> ForecastResult:
    """Call the provider in a worker thread and stop waiting after the time limit."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(provider.forecast, snap, s.horizon_weeks).result(s.timeout_seconds)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def forecast_with_fallback(provider: ForecastProvider, snap: Snapshot, s: Settings) -> Outcome:
    """Return the provider's forecast, or the SBA baseline with an error code (NFR-03)."""
    baseline = SBAProvider().forecast(snap, s.horizon_weeks)
    n = len(snap.biblionumbers)
    try:
        result = call_with_timeout(provider, snap, s)
    except FutureTimeout:
        return Outcome(baseline, baseline, np.zeros(n, bool), "fallback", "timeout")
    except ProviderError as exc:
        return Outcome(baseline, baseline, np.zeros(n, bool), "fallback", exc.code)
    except Exception as exc:  # any provider crash must not stop the run
        return Outcome(baseline, baseline, np.zeros(n, bool), "fallback", type(exc).__name__)
    return Outcome(result, baseline, np.ones(n, bool))


def check_output(o: Outcome, snap: Snapshot, s: Settings, run_id: int) -> None:
    """Reject unusable AI rows; too many rejected rows means the whole run falls back."""
    if not o.use_ai.any():
        return
    good = validator.check_output(o.result, snap, s.horizon_weeks, s.max_output_factor)
    if (~good).mean() > s.max_rejected_share:
        o.result, o.use_ai = o.baseline, np.zeros(len(good), bool)
        o.status, o.error_code = "fallback", "output_rejected"
        return
    for k in np.where(~good)[0]:
        audit.event("output_rejected", run_id=run_id,
                    biblionumber=int(snap.biblionumbers[k]), provider=o.result.provider)
    o.use_ai = good
    if (~good).any():
        o.status = "partial"


def build_recommendations(o: Outcome, snap: Snapshot, s: Settings) -> list[Recommendation]:
    """Apply the deterministic rules to each title's chosen forecast."""
    hist = snap.history_weeks()
    recs = []
    for k, bib in enumerate(snap.biblionumbers):
        src = o.result if o.use_ai[k] else o.baseline
        recs.append(recommend(RuleInput(
            int(bib), snap.itypes[k], int(snap.active_holds[k, -1]), int(snap.holdable[k]),
            int(snap.pending[k]), int(hist[k]), src.median[k], src.low[k], src.high[k],
            "ai" if o.use_ai[k] else "baseline"), s))
    return recs


def store(conn, run_id: int, snap: Snapshot, o: Outcome, recs: list[Recommendation],
          horizon: int) -> None:
    """Write hd_snapshot, hd_forecast and hd_recommendation rows in one transaction."""
    week = cal.iso_week(snap.n_weeks - 1)
    snapshot_rows, forecast_rows = [], []
    for k, bib in enumerate(snap.biblionumbers):
        src = o.result if o.use_ai[k] else o.baseline
        snapshot_rows.append((run_id, int(bib), week, int(snap.new_holds[k, -1]),
                              int(snap.checkouts[k, -1]), int(snap.active_holds[k, -1]),
                              int(snap.holdable[k]), int(snap.pending[k]), snap.itypes[k]))
        forecast_rows += [(run_id, int(bib), h + 1, float(src.median[k, h]),
                           float(src.low[k, h]), float(src.high[k, h]),
                           float(o.baseline.median[k, h]), src.provider) for h in range(horizon)]
    conn.executemany(
        "INSERT INTO hd_snapshot (run_id, biblionumber, iso_week, new_holds, checkouts, "
        "active_holds, holdable_items, pending_orders, itype) VALUES (?,?,?,?,?,?,?,?,?)",
        snapshot_rows)
    conn.executemany(
        "INSERT INTO hd_forecast (run_id, biblionumber, week_ahead, median, low_80, high_80, "
        "baseline_sba, provider) VALUES (?,?,?,?,?,?,?,?)", forecast_rows)
    conn.executemany(
        "INSERT INTO hd_recommendation (run_id, biblionumber, expected_queue, queue_low, "
        "queue_high, target_ratio, copies_recommended, status, reason, origin) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(run_id, r.biblionumber, r.expected_queue, r.queue_low, r.queue_high, r.target_ratio,
          r.copies_recommended, r.status, r.reason, r.origin) for r in recs])


def finish_run(conn, run_id: int, o: Outcome, recs: list[Recommendation], ms: float) -> None:
    """Close the run log row and write the audit summary."""
    conn.execute(
        "UPDATE hd_run_log SET finished_at=?, provider_used=?, status=?, titles_processed=?, "
        "error_code=?, latency_ms=? WHERE run_id=?",
        (now(), o.result.provider, o.status, len(recs), o.error_code, ms, run_id))
    conn.commit()
    audit.event("run_finished", run_id=run_id, provider=o.result.provider,
                model_version=o.result.model_version, status=o.status, error_code=o.error_code,
                titles=len(recs), provider_latency_ms=round(o.result.latency_ms, 1),
                total_latency_ms=round(ms, 1),
                needs_review=sum(r.status == "needs_review" for r in recs),
                blocked=sum(r.status == "blocked" for r in recs))
    for r in recs:
        if r.copies_recommended > 0 or r.status != "ok":
            audit.event("recommendation", run_id=run_id, biblionumber=r.biblionumber,
                        origin=r.origin, expected_queue=r.expected_queue,
                        range=[r.queue_low, r.queue_high], copies=r.copies_recommended,
                        status=r.status, reason=r.reason)
