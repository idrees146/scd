"""Summarise results/a4/a4_results.csv into the Question 3 tables (every report figure comes from here).

Usage: python eval/a4_summary.py --csv results/a4/a4_results.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from collections import defaultdict

WATTS, RS_PER_KWH = 30.0, 60.0  # laptop power under load; Pakistani tariff estimate


def load(path):
    """Read the results CSV."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def rows_for(rows, version, run="1", category=None):
    """Rows of one version and run, optionally one category."""
    return [r for r in rows if r["version"] == version and r["run"] == run
            and (category is None or r["category"] == category)]


def passed(rows):
    """Number of passing rows."""
    return sum(r["pass"] == "pass" for r in rows)


def main(argv=None):
    """Print every Question 3 figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/a4/a4_results.csv")
    args = ap.parse_args(argv)
    rows = load(args.csv)
    versions = ("V0", "V1", "V2")
    print("== Pass rate, all cases")
    for v in versions:
        runs = sorted({r["run"] for r in rows if r["version"] == v})
        parts = [f"run {k}: {passed(rows_for(rows, v, k))}/30" for k in runs]
        print(f"{v}: " + ", ".join(parts))
    print("== Pass rate per category (run 1)")
    for v in versions:
        print(v, "  ".join(f"{c} {passed(rows_for(rows, v, category=c))}/"
                           f"{len(rows_for(rows, v, category=c))}"
                           for c in ("common", "rare", "difficult")))
    print("== MAE and bias of the 8 week total (run 1)")
    for v in versions:
        r1 = rows_for(rows, v)
        mae = st.mean(float(r["abs_error"]) for r in r1)
        bias = st.mean(float(r["output_8_weeks"]) - int(r["actual_8_weeks"]) for r in r1)
        print(f"{v}: MAE {mae:.3f}  bias {bias:+.3f}  sum abs error "
              f"{sum(float(r['abs_error']) for r in r1):.3f}")
    print("== Consistency (same pass or fail and same output in all runs)")
    for v in ("V1", "V2"):
        seen = defaultdict(set)
        for r in rows:
            if r["version"] == v:
                seen[r["case_id"]].add((r["pass"], r["output_8_weeks"]))
        print(f"{v}: {sum(len(s) == 1 for s in seen.values())}/30")
    print("== Fallback used (all runs)")
    for v in ("V1", "V2"):
        print(f"{v}: {sum(r['fallback'] == 'yes' for r in rows if r['version'] == v)}")
    print("== Response time per case (run 1), training time per run")
    for v in versions:
        ms = [float(r["response_ms"]) for r in rows_for(rows, v)]
        trains = sorted({(r["run"], r["train_s"]) for r in rows if r["version"] == v})
        cpu_s = st.median(ms) * 1000 / 1000
        kwh = cpu_s * WATTS / 3.6e6
        print(f"{v}: median {st.median(ms):.1f} ms  slowest {max(ms):.1f} ms  train {trains}  "
              f"1,000 requests = {cpu_s:.1f} s = {kwh:.6f} kWh = Rs {kwh * RS_PER_KWH:.4f}")
    for other in ("V0", "V1"):
        a, b = rows_for(rows, "V2"), {r["case_id"]: r for r in rows_for(rows, other)}
        box = defaultdict(list)
        for r in a:
            box[(r["pass"], b[r["case_id"]]["pass"])].append(r["case_id"])
        print(f"== V2 against {other} (run 1)")
        for key in (("pass", "pass"), ("pass", "fail"), ("fail", "pass"), ("fail", "fail")):
            print(f"V2 {key[0]}, {other} {key[1]}: {len(box[key])}  {' '.join(box[key])}")


if __name__ == "__main__":
    main()
