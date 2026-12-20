"""Build the Assignment 4 test set: 30 new title windows that were not used in Assignment 3.

Source: a NEW simulated Koha library made with generator seed 2027 (Assignment 3 used seed 42),
so no title, week or hold in this set appeared in any Assignment 3 test or back test.

Cases are chosen only from data before the origin (week 148), never from the outcome:
  15 common:    average of at least 1 new hold per week in the 26 weeks before the origin
  10 rare:      average below 0.25 per week, at least 26 weeks in the catalogue
   5 difficult: 2 new bestsellers with only 2 to 12 weeks of history (cold start),
                2 textbooks with large past term peaks but a quiet term now (misleading history),
                1 DVD (seasonal, few titles of its kind)

The correct answer for each case is the real number of new holds in weeks 148 to 155, which the
simulator recorded. It is written to the CSV only after the cases are chosen.

Usage: python eval/a4_testset.py --db data/koha_a4.db --out eval/a4_testset.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from holddemand.data.db import connect  # noqa: E402
from holddemand.data.extractor import DemandExtractor  # noqa: E402
from holddemand.rules.validator import check_snapshot  # noqa: E402

ORIGIN, HORIZON, PICK_SEED = 148, 8, 2027


def choose(rng, pool, n):
    """Pick n titles from a pool without replacement, in a fixed order."""
    pool = np.sort(np.asarray(pool))
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


def main(argv=None):
    """Select the cases and write the CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/koha_a4.db")
    ap.add_argument("--out", default="eval/a4_testset.csv")
    args = ap.parse_args(argv)
    conn = connect(args.db)
    snap = DemandExtractor(conn).extract()
    profiles = np.array([r[0].split("(")[-1].rstrip(")") for r in
                         conn.execute("SELECT title FROM biblio ORDER BY biblionumber")])
    conn.close()
    past = snap.upto(ORIGIN)
    ok = check_snapshot(past).keep & (snap.first_week < ORIGIN - 1) & (snap.holdable > 0)
    hist = ORIGIN - snap.first_week
    mean26 = past.new_holds[:, -26:].sum(axis=1) / np.clip(hist, 1, 26)
    peak_before = past.new_holds.max(axis=1)
    rng = np.random.default_rng(PICK_SEED)

    cold = np.where(ok & (profiles == "bestseller") & (hist >= 2) & (hist <= 12))[0]
    text = np.where(ok & (profiles == "textbook"))[0]
    text = text[np.argsort(-peak_before[text], kind="stable")][:2]  # largest past peaks
    dvd = np.where(ok & (profiles == "dvd") & (hist >= 52))[0]
    difficult = {
        "cold start bestseller (2 to 12 weeks of history)": choose(rng, cold, 2),
        "textbook with large past peaks, quiet term now": sorted(text.tolist()),
        "seasonal DVD": choose(rng, dvd, 1),
    }
    taken = {k for ks in difficult.values() for k in ks}
    free = np.array([k not in taken for k in range(len(ok))])
    common = choose(rng, np.where(ok & free & (mean26 >= 1.0) & (hist >= 26))[0], 15)
    rare = choose(rng, np.where(ok & free & (mean26 < 0.25) & (hist >= 26))[0], 10)

    cases = [(k, "common", "at least 1 hold per week before the origin") for k in common]
    cases += [(k, "rare", "under 0.25 holds per week before the origin") for k in rare]
    cases += [(k, "difficult", why) for why, ks in difficult.items() for k in ks]
    future = snap.new_holds[:, ORIGIN:ORIGIN + HORIZON]
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "category", "biblionumber", "profile", "history_weeks",
                    "mean_per_week_before", "why_chosen", "actual_8_weeks", "actual_weekly"])
        for i, (k, cat, why) in enumerate(cases, start=1):
            w.writerow([f"A4-{i:02d}", cat, int(snap.biblionumbers[k]), profiles[k],
                        int(min(hist[k], 156)), f"{mean26[k]:.2f}", why, int(future[k].sum()),
                        " ".join(str(int(v)) for v in future[k])])
    print(f"wrote {len(cases)} cases to {args.out}")


if __name__ == "__main__":
    main()
