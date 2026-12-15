"""Command line entry point: python -m holddemand.cli <command>."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from holddemand.ai import lightgbm_provider
from holddemand.ai.sba import SBAProvider
from holddemand.config import settings as cfg
from holddemand.data.db import connect, create_schema, retrieve_data
from holddemand.data.extractor import DemandExtractor
from holddemand.data.koha_report import hold_ratios
from holddemand.rules.validator import ValidationError
from holddemand.service import audit, review
from holddemand.service.nightly import run_nightly


def _open():
    base = cfg.load()
    conn = connect(base.db_path)
    create_schema(conn)
    s = cfg.load(db_overrides=retrieve_data(conn))
    audit.setup(s.log_path)
    return conn, s


def cmd_train(args) -> None:
    """Train the LightGBM models on all complete weeks and make them active."""
    conn, s = _open()
    snap = DemandExtractor(conn).extract()
    models = lightgbm_provider.train(snap, s.horizon_weeks, seed=args.seed)
    models.save(s.model_dir)
    conn.execute("UPDATE hd_model_version SET active=0")
    conn.execute(
        "INSERT INTO hd_model_version (provider, model_name, trained_at, training_weeks, "
        "features, active) VALUES ('lightgbm', ?, ?, ?, ?, 1)",
        (models.version, datetime.now(UTC).isoformat(timespec="seconds"), snap.n_weeks,
         json.dumps(lightgbm_provider.features.FEATURES)),
    )
    conn.commit()
    print(f"trained {models.version} on {snap.n_weeks} weeks, {len(snap.biblionumbers)} titles")


def cmd_nightly(args) -> None:
    """Run the nightly job once and print a summary."""
    conn, s = _open()
    run_id = run_nightly(conn, s, SBAProvider() if args.sba else None)
    row = conn.execute("SELECT * FROM hd_run_log WHERE run_id=?", (run_id,)).fetchone()
    print(f"run {run_id}: status={row['status']} provider={row['provider_used']} "
          f"titles={row['titles_processed']} error={row['error_code']} "
          f"time={row['latency_ms']:.0f} ms")
    counts = conn.execute(
        "SELECT status, origin, COUNT(*) n, SUM(copies_recommended > 0) buy "
        "FROM hd_recommendation WHERE run_id=? GROUP BY status, origin", (run_id,)
    ).fetchall()
    for c in counts:
        print(f"  {c['status']:<13} origin={c['origin']:<8} titles={c['n']:<4} to_buy={c['buy']}")


def cmd_list(args) -> None:
    """Show the top recommendations of the latest run (the Hold Demand Review list)."""
    conn, _ = _open()
    run_id = conn.execute("SELECT MAX(run_id) FROM hd_run_log").fetchone()[0]
    rows = conn.execute(
        "SELECT recommendation_id id, biblionumber bib, expected_queue q, queue_low lo, "
        "queue_high hi, copies_recommended c, status, origin FROM hd_recommendation "
        "WHERE run_id=? AND (copies_recommended > 0 OR status != 'ok') "
        "ORDER BY copies_recommended DESC, q DESC LIMIT ?", (run_id, args.limit)
    ).fetchall()
    print(f"run {run_id}  id    title  queue (80% range)  copies  status        label")
    for r in rows:
        label = "AI forecast" if r["origin"] == "ai" else "Baseline forecast"
        print(f"{'':7}{r['id']:<6}{r['bib']:<7}{r['q']:>3} ({r['lo']} to {r['hi']})"
              f"{'':<6}{r['c']:<8}{r['status']:<14}{label}")


def cmd_review(args) -> None:
    """Record one librarian decision."""
    conn, _ = _open()
    try:
        out = review.decide(conn, args.id, args.staff, args.action, args.quantity, args.reason,
                            args.confirm)
    except (ValidationError, review.PermissionDeniedError) as exc:
        print(f"refused: {exc}")
        raise SystemExit(2) from exc
    print(json.dumps(out))


def cmd_report(args) -> None:
    """Print the traditional Hold Ratios report."""
    conn, _ = _open()
    for row in hold_ratios(conn, args.ratio)[: args.limit]:
        print(row)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one command."""
    ap = argparse.ArgumentParser(prog="holddemand")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_train)
    p = sub.add_parser("nightly")
    p.add_argument("--sba", action="store_true", help="force the baseline provider")
    p.set_defaults(func=cmd_nightly)
    p = sub.add_parser("list")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("review")
    p.add_argument("id", type=int)
    p.add_argument("action", choices=review.ACTIONS)
    p.add_argument("--staff", type=int, required=True)
    p.add_argument("--quantity", type=int)
    p.add_argument("--reason")
    p.add_argument("--confirm", action="store_true")
    p.set_defaults(func=cmd_review)
    p = sub.add_parser("report")
    p.add_argument("--ratio", type=float)
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
