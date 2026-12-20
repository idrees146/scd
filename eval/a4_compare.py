"""Assignment 4 comparison: run V0, V1 or V2 on the 30 case test set and append to a CSV.

Each case goes through the real nightly path for one title: forecast_with_fallback() (time limit,
error handling, SBA fallback) and check_output() (output validation). The response time of a case
is the wall time of those two calls. The model is trained once per run on weeks 0 to 147.

The code under test is loaded from --src, so V1 can be run from a checkout of tag a3-final:
  git worktree add ../v1 a3-final
  python eval/a4_compare.py --version V0 --src src --runs 1
  python eval/a4_compare.py --version V1 --src ../v1/src --runs 3
  python eval/a4_compare.py --version V2 --src src --runs 3
Pass rule and criteria: docs/a4_plan.md.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
import time
from pathlib import Path

import numpy as np

ORIGIN, HORIZON, SEED = 148, 8, 1
FIELDS = ["case_id", "category", "biblionumber", "version", "run", "output_8_weeks",
          "low_8_weeks", "high_8_weeks", "actual_8_weeks", "abs_error", "error_limit",
          "pass", "fallback", "status", "response_ms", "model_version", "train_s"]


def error_limit(actual: float) -> float:
    """Pass rule from docs/a4_plan.md: within max(2, 25% of the actual total)."""
    return max(2.0, 0.25 * actual)


def load_code(src: str):
    """Import the holddemand package from the given source folder."""
    sys.path.insert(0, str(Path(src).resolve()))
    names = ["holddemand.config.settings", "holddemand.data.db", "holddemand.data.extractor",
             "holddemand.rules.validator", "holddemand.service.nightly",
             "holddemand.ai.lightgbm_provider", "holddemand.ai.sba"]
    return {n.rsplit(".", 1)[1]: importlib.import_module(n) for n in names}


def read_cases(path: str) -> list[dict]:
    """Read the test set CSV."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def one_run(m, version: str, run: int, cases: list[dict], db: str) -> list[dict]:
    """Train (AI versions) and forecast every case once."""
    s = m["settings"].load()
    conn = m["db"].connect(db)
    snap = m["extractor"].DemandExtractor(conn).extract()
    conn.close()
    past = snap.upto(ORIGIN)
    past = past.subset(m["validator"].check_snapshot(past).keep)
    train_s = 0.0
    if version == "V0":
        provider = m["sba"].SBAProvider()
    else:
        started = time.perf_counter()
        models = m["lightgbm_provider"].train(past, HORIZON, seed=SEED)
        train_s = time.perf_counter() - started
        provider = m["lightgbm_provider"].LightGBMProvider("unused", models)
    rows = []
    for c in cases:
        one = past.subset(past.biblionumbers == int(c["biblionumber"]))
        started = time.perf_counter()
        outcome = m["nightly"].forecast_with_fallback(provider, one, s)
        m["nightly"].check_output(outcome, one, s, run_id=0)
        ms = (time.perf_counter() - started) * 1000
        used = outcome.result if outcome.use_ai[0] else outcome.baseline
        out = float(used.median[0].sum())
        actual = float(c["actual_8_weeks"])
        err, lim = abs(out - actual), error_limit(actual)
        rows.append({
            "case_id": c["case_id"], "category": c["category"], "biblionumber": c["biblionumber"],
            "version": version, "run": run, "output_8_weeks": round(out, 3),
            "low_8_weeks": round(float(used.low[0].sum()), 3),
            "high_8_weeks": round(float(used.high[0].sum()), 3),
            "actual_8_weeks": int(actual), "abs_error": round(err, 3), "error_limit": lim,
            "pass": "pass" if err <= lim else "fail",
            "fallback": "yes" if version != "V0" and not outcome.use_ai[0] else "no",
            "status": outcome.status, "response_ms": round(ms, 2),
            "model_version": used.model_version, "train_s": round(train_s, 1),
        })
    return rows


def main(argv=None):
    """Command line entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True, choices=["V0", "V1", "V2"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--db", default="data/koha_a4.db")
    ap.add_argument("--cases", default="eval/a4_testset.csv")
    ap.add_argument("--out", default="results/a4/a4_results.csv")
    args = ap.parse_args(argv)
    m = load_code(args.src)
    cases = read_cases(args.cases)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for run in range(1, args.runs + 1):
            rows = one_run(m, args.version, run, cases, args.db)
            w.writerows(rows)
            fh.flush()
            passed = sum(r["pass"] == "pass" for r in rows)
            mae = np.mean([r["abs_error"] for r in rows])
            bias = np.mean([r["output_8_weeks"] - r["actual_8_weeks"] for r in rows])
            ms = [r["response_ms"] for r in rows]
            print(f"{args.version} run {run}: pass {passed}/{len(rows)}  MAE {mae:.3f}  "
                  f"bias {bias:+.3f}  median {np.median(ms):.1f} ms  max {max(ms):.1f} ms  "
                  f"train {rows[0]['train_s']} s", flush=True)


if __name__ == "__main__":
    main()
