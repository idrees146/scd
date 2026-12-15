"""The nightly job (cronjob_nightly in the Koha plugin): extract, forecast, check, store."""

from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime

import numpy as np

from holddemand.ai.base import ForecastProvider
from holddemand.ai.registry import make_provider
from holddemand.ai.sba import SBAProvider
from holddemand.config.settings import Settings
from holddemand.data import calendar as cal
from holddemand.data.extractor import DemandExtractor
from holddemand.domain import ProviderError
from holddemand.rules import validator
from holddemand.rules.recommendation import RuleInput, recommend
from holddemand.service import audit


def now() -> str:
    """Return the current UTC time as text."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def run_nightly(conn: sqlite3.Connection, s: Settings, provider: ForecastProvider | None = None,
                end_week: int = cal.N_WEEKS) -> int:
    """Run one complete nightly operation and return its run_id."""
    provider = provider or make_provider(s)
    started = time.perf_counter()
    run_id = conn.execute(
        "INSERT INTO hd_run_log (started_at, status) VALUES (?, 'running')", (now(),)
    ).lastrowid
    conn.commit()
    snap = DemandExtractor(conn).extract(end_week)
    check = validator.check_snapshot(snap)
    for bib, why in check.skipped.items():
        audit.event("title_skipped", run_id=run_id, biblionumber=bib, reason=why)
    snap = snap.subset(check.keep)
    status, error_code = "ok", None
    baseline = SBAProvider().forecast(snap, s.horizon_weeks)
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(provider.forecast, snap, s.horizon_weeks)
        result = future.result(timeout=s.timeout_seconds)
    except FutureTimeout:
        result, status, error_code = baseline, "fallback", "timeout"
    except ProviderError as exc:
        result, status, error_code = baseline, "fallback", exc.code
    except Exception as exc:  # any provider crash must not stop the run (NFR-03)
        result, status, error_code = baseline, "fallback", type(exc).__name__
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    good = validator.check_output(result, snap, s.horizon_weeks, s.max_output_factor)
    if result is not baseline and (~good).mean() > s.max_rejected_share:
        result, status, error_code = baseline, "fallback", "output_rejected"
        good = np.ones(len(good), dtype=bool)
    elif result is not baseline and (~good).any():
        status = "partial"
        for k in np.where(~good)[0]:
            audit.event("output_rejected", run_id=run_id,
                        biblionumber=int(snap.biblionumbers[k]), provider=result.provider)
    origin_ai = result is not baseline
    hist = snap.history_weeks()
    recs = []
    for k, bib in enumerate(snap.biblionumbers):
        use_ai = origin_ai and good[k]
        src = result if use_ai else baseline
        r = RuleInput(int(bib), snap.itypes[k], int(snap.active_holds[k, -1]),
                      int(snap.holdable[k]), int(snap.pending[k]), int(hist[k]),
                      src.median[k], src.low[k], src.high[k], "ai" if use_ai else "baseline")
        recs.append(recommend(r, s))
        week = cal.iso_week(snap.n_weeks - 1)
        conn.execute(
            "INSERT INTO hd_snapshot (run_id, biblionumber, iso_week, new_holds, checkouts, "
            "active_holds, holdable_items, pending_orders, itype) VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, int(bib), week, int(snap.new_holds[k, -1]), int(snap.checkouts[k, -1]),
             int(snap.active_holds[k, -1]), int(snap.holdable[k]), int(snap.pending[k]),
             snap.itypes[k]),
        )
        conn.executemany(
            "INSERT INTO hd_forecast (run_id, biblionumber, week_ahead, median, low_80, high_80, "
            "baseline_sba, provider) VALUES (?,?,?,?,?,?,?,?)",
            [(run_id, int(bib), h + 1, float(src.median[k, h]), float(src.low[k, h]),
              float(src.high[k, h]), float(baseline.median[k, h]), src.provider)
             for h in range(s.horizon_weeks)],
        )
    conn.executemany(
        "INSERT INTO hd_recommendation (run_id, biblionumber, expected_queue, queue_low, "
        "queue_high, target_ratio, copies_recommended, status, reason, origin) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(run_id, r.biblionumber, r.expected_queue, r.queue_low, r.queue_high, r.target_ratio,
          r.copies_recommended, r.status, r.reason, r.origin) for r in recs],
    )
    latency = (time.perf_counter() - started) * 1000
    conn.execute(
        "UPDATE hd_run_log SET finished_at=?, provider_used=?, status=?, titles_processed=?, "
        "error_code=?, latency_ms=? WHERE run_id=?",
        (now(), result.provider, status, len(recs), error_code, latency, run_id),
    )
    conn.commit()
    audit.event("run_finished", run_id=run_id, provider=result.provider,
                model_version=result.model_version, status=status, error_code=error_code,
                titles=len(recs), provider_latency_ms=round(result.latency_ms, 1),
                total_latency_ms=round(latency, 1),
                needs_review=sum(r.status == "needs_review" for r in recs),
                blocked=sum(r.status == "blocked" for r in recs))
    for r in recs:
        if r.copies_recommended > 0 or r.status != "ok":
            audit.event("recommendation", run_id=run_id, biblionumber=r.biblionumber,
                        origin=r.origin, expected_queue=r.expected_queue,
                        range=[r.queue_low, r.queue_high], copies=r.copies_recommended,
                        status=r.status, reason=r.reason)
    return run_id
