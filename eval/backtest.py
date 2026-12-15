"""Rolling origin back-test of M0 to M3 on the same titles and weeks (Assignment 1, Section 9).

M0 Koha Hold Ratios rule (current holds / copies >= HoldRatioDefault 3)
M1 non AI growth rule (M0, or last 4 weeks at least 1.5 times the previous 4)
M2 SBA baseline forecast + the same recommendation rules
M3 LightGBM quantile forecast + the same recommendation rules

Usage: python eval/backtest.py --db data/koha_sim.db --seeds 1 2 3 --out results/backtest.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from holddemand.ai import lightgbm_provider as lgbm  # noqa: E402
from holddemand.ai.sba import SBAProvider  # noqa: E402
from holddemand.config import settings as cfg  # noqa: E402
from holddemand.data.db import connect  # noqa: E402
from holddemand.data.extractor import DemandExtractor  # noqa: E402
from holddemand.rules.recommendation import RuleInput, copies_needed, recommend  # noqa: E402
from holddemand.rules.validator import check_snapshot  # noqa: E402

KOHA_RATIO = 3.0


def demand_group(train_mean: float) -> str:
    """Group a title by its average weekly holds before the origin."""
    if train_mean < 0.25:
        return "rare (<0.25 per week)"
    if train_mean < 1.0:
        return "medium (0.25 to 1)"
    return "common (>=1 per week)"


def flags_from_forecast(snap, t, fc, s, keep):
    """Return True per title where the rules recommend at least one copy."""
    out = np.zeros(len(snap.biblionumbers), dtype=bool)
    for k in np.where(keep)[0]:
        r = RuleInput(int(snap.biblionumbers[k]), snap.itypes[k], int(snap.active_holds[k, t - 1]),
                      int(snap.holdable[k]), int(snap.pending[k]), 99,
                      fc.median[k], fc.low[k], fc.high[k], "x")
        out[k] = recommend(r, s).copies_recommended > 0
    return out


def truth_flags(snap, t, h, s):
    """A title truly needed copies if its real queue peak in the horizon exceeded the target."""
    peak = snap.active_holds[:, t:t + h].max(axis=1)
    return np.array([
        copies_needed(peak[k], s.target_for(snap.itypes[k]), snap.holdable[k], snap.pending[k]) > 0
        for k in range(len(peak))
    ])


def prf(pred, truth):
    """Precision, recall and counts for boolean flags."""
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def one_origin(snap, labels, t, h, seed, s):
    """Evaluate every method at origin t. Returns per title-week errors and flag results."""
    train = snap.upto(t)
    keep = check_snapshot(train).keep & (snap.first_week < t)
    actual = snap.new_holds[:, t:t + h].astype(float)
    sba = SBAProvider().forecast(train, h)
    started = time.perf_counter()
    models = lgbm.train(train, h, seed=seed)
    train_s = time.perf_counter() - started
    started = time.perf_counter()
    q = lgbm.predict(models, train, h)
    predict_ms = (time.perf_counter() - started) * 1000
    m3 = type(sba)(q["median"], q["low"], q["high"], "lightgbm", models.version)
    truth = truth_flags(snap, t, h, s)
    active_now = snap.active_holds[:, t - 1]
    hold = np.maximum(snap.holdable, 1)
    m0 = (snap.holdable > 0) & (active_now / hold >= KOHA_RATIO)
    last4 = snap.new_holds[:, t - 4:t].sum(axis=1)
    prev4 = snap.new_holds[:, t - 8:t - 4].sum(axis=1)
    m1 = m0 | ((snap.holdable > 0) & (last4 >= 4) & (last4 >= 1.5 * np.maximum(prev4, 1)))
    m2 = flags_from_forecast(snap, t, sba, s, keep)
    m3f = flags_from_forecast(snap, t, m3, s, keep)
    pos_rows = keep & (snap.holdable > 0)
    early = pos_rows & truth & ~m0  # needed copies but the Koha report did not show it yet
    train_mean = snap.new_holds[:, max(t - 26, 0):t].mean(axis=1)
    rows = []
    for k in np.where(keep)[0]:
        for j in range(h):
            rows.append((int(snap.biblionumbers[k]), t, j + 1, labels[k],
                         demand_group(train_mean[k]), actual[k, j], sba.median[k, j],
                         m3.median[k, j], m3.low[k, j], m3.high[k, j]))
    flags = {name: prf(f[pos_rows], truth[pos_rows])
             for name, f in (("M0", m0), ("M1", m1), ("M2", m2), ("M3", m3f))}
    for name, f in (("M0", m0), ("M1", m1), ("M2", m2), ("M3", m3f)):
        flags[name]["early_caught"] = int((f & early).sum())
    flags["early_total"] = int(early.sum())
    timing = {"train_s": train_s, "predict_ms": predict_ms, "titles": int(keep.sum())}
    return rows, flags, timing


def summarise(rows):
    """MAE, bias and 80% coverage, overall and by group."""
    arr = np.array([r[5:] for r in rows], dtype=float)
    y, m2, m3, lo, hi = arr.T
    groups = {}
    for key_idx, key_name in ((4, "demand"), (3, "profile")):
        for g in sorted({r[key_idx] for r in rows}):
            mask = np.array([r[key_idx] == g for r in rows])
            groups[f"{key_name}:{g}"] = {
                "n": int(mask.sum()),
                "mae_sba": float(np.abs(m2[mask] - y[mask]).mean()),
                "mae_lgbm": float(np.abs(m3[mask] - y[mask]).mean()),
            }
    return {
        "n_title_weeks": len(rows),
        "mae_sba": float(np.abs(m2 - y).mean()), "mae_lgbm": float(np.abs(m3 - y).mean()),
        "bias_sba": float((m2 - y).mean()), "bias_lgbm": float((m3 - y).mean()),
        "coverage80_lgbm": float(((y >= lo) & (y <= hi)).mean()),
        "groups": groups,
    }


def run_backtest(snap, labels, origins, seeds, h, s):
    """Run all origins for each seed and return a JSON friendly result."""
    out = {"origins": list(origins), "horizon": h, "seeds": {}}
    for seed in seeds:
        all_rows, flag_list, timings = [], [], []
        for t in origins:
            rows, flags, timing = one_origin(snap, labels, t, h, seed, s)
            all_rows += rows
            flag_list.append(flags)
            timings.append(timing)
            print(f"seed {seed} origin {t}: train {timing['train_s']:.1f}s", flush=True)
        agg = {}
        for name in ("M0", "M1", "M2", "M3"):
            tp = sum(f[name]["tp"] for f in flag_list)
            fp = sum(f[name]["fp"] for f in flag_list)
            fn = sum(f[name]["fn"] for f in flag_list)
            agg[name] = {"precision": tp / (tp + fp) if tp + fp else None,
                         "recall": tp / (tp + fn) if tp + fn else None,
                         "tp": tp, "fp": fp, "fn": fn,
                         "early_caught": sum(f[name]["early_caught"] for f in flag_list)}
        agg["early_total"] = sum(f["early_total"] for f in flag_list)
        out["seeds"][str(seed)] = {"forecast": summarise(all_rows), "flags": agg,
                                   "timing": timings}
        out.setdefault("rows_seed1", all_rows if seed == seeds[0] else None)
    out["peak_memory_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


def main(argv=None):
    """Command line entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/koha_sim.db")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--first", type=int, default=108)
    ap.add_argument("--last", type=int, default=148)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--out", default="results/backtest.json")
    args = ap.parse_args(argv)
    s = cfg.load()
    conn = connect(args.db)
    snap = DemandExtractor(conn).extract()
    labels = [r[0].split("(")[-1].rstrip(")") for r in
              conn.execute("SELECT title FROM biblio ORDER BY biblionumber")]
    res = run_backtest(snap, labels, range(args.first, args.last + 1, args.step), args.seeds,
                       s.horizon_weeks, s)
    rows = res.pop("rows_seed1")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    with open(Path(args.out).with_suffix(".rows.csv"), "w") as fh:
        fh.write("biblionumber,origin,h,profile,group,actual,sba,lgbm,low,high\n")
        fh.writelines(",".join(map(str, r)) + "\n" for r in rows)
    for seed, r in res["seeds"].items():
        f = r["forecast"]
        print(f"seed {seed}: MAE SBA {f['mae_sba']:.3f}  LightGBM {f['mae_lgbm']:.3f}  "
              f"gain {1 - f['mae_lgbm'] / f['mae_sba']:.1%}  coverage80 {f['coverage80_lgbm']:.1%}")


if __name__ == "__main__":
    main()
