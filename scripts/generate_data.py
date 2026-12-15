"""Generate a synthetic Koha database (seeded, reproducible).

The data is SIMULATED. It follows the Koha table structure so the plugin code can run
against it, but no number in it comes from a real library.

Usage: python scripts/generate_data.py --db data/koha_sim.db --titles 600 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from datetime import timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from holddemand.data import calendar as cal  # noqa: E402
from holddemand.data.db import connect, create_schema  # noqa: E402

PROFILES = {  # share of titles, item type
    "steady": (0.30, "BOOK"),
    "textbook": (0.15, "TEXTBOOK"),
    "bestseller": (0.15, "NEWFIC"),
    "rare": (0.35, "BOOK"),
    "dvd": (0.05, "DVD"),
}
FIRST = ["Ali", "Sara", "Usman", "Ayesha", "Hamza", "Fatima", "Bilal", "Zainab", "Omar", "Hira"]
LAST = ["Khan", "Ahmed", "Raza", "Malik", "Iqbal", "Shah", "Butt", "Qureshi", "Javed", "Aslam"]


def demand_curve(rng: np.random.Generator, profile: str) -> tuple[np.ndarray, int]:
    """Return expected weekly new holds for one title and the week it entered the catalogue."""
    w = np.arange(cal.N_WEEKS)
    woy = np.array([cal.week_start(i).isocalendar()[1] for i in w])
    first_week = 0
    if profile == "steady":
        base = rng.lognormal(np.log(0.6), 0.6)
        lam = base * np.linspace(1.0, rng.uniform(0.6, 1.5), cal.N_WEEKS)
    elif profile == "textbook":
        lam = np.full(cal.N_WEEKS, rng.uniform(0.1, 0.4))
        amp = rng.uniform(2.0, 6.0)
        lam = lam + amp * (((woy >= 5) & (woy <= 9)) | ((woy >= 35) & (woy <= 39)))
    elif profile == "bestseller":
        first_week = int(rng.integers(0, cal.N_WEEKS - 1))
        amp, half_life = rng.uniform(4.0, 14.0), rng.uniform(3.0, 10.0)
        age = np.clip(w - first_week, 0, None)
        lam = np.where(w >= first_week, amp * 0.5 ** (age / half_life) + 0.2, 0.0)
    elif profile == "rare":
        lam = np.full(cal.N_WEEKS, rng.uniform(0.02, 0.25))
    else:  # dvd, summer peak
        lam = rng.uniform(0.4, 1.0) * (1 + 0.5 * np.sin((woy - 13) / 52 * 2 * np.pi))
    lam = np.where((woy >= 51) | (woy == 1), lam * 0.5, lam)  # winter break dip
    return lam, first_week


def simulate_title(rng, lam, holdable, loan_weeks=3):
    """Simulate holds placed, filled and cancelled for one title, week by week."""
    events, queue, capacity = [], deque(), 0.0
    for wk in range(cal.N_WEEKS):
        n_new = rng.poisson(lam[wk] * rng.gamma(2.0, 0.5)) if lam[wk] > 0 else 0
        for _ in range(n_new):
            placed = cal.week_start(wk) + timedelta(days=int(rng.integers(0, 7)))
            cancel_wk = wk + int(rng.integers(4, 21))  # patron gives up or the hold expires
            queue.append({"placed": placed, "cancel_wk": cancel_wk})
        for hold in [h for h in queue if h["cancel_wk"] == wk]:
            queue.remove(hold)
            hold["cancelled"] = cal.week_start(wk) + timedelta(days=int(rng.integers(0, 7)))
            events.append(hold)
        capacity += holdable / loan_weeks
        while queue and capacity >= 1:
            hold = queue.popleft()
            day = max(hold["placed"], cal.week_start(wk)) + timedelta(days=int(rng.integers(0, 3)))
            hold["filled"] = day
            events.append(hold)
            capacity -= 1
        if not queue:
            capacity = min(capacity, 1.0)
    return events, list(queue)


def main(argv: list[str] | None = None) -> None:
    """Build the database file."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default="data/koha_sim.db")
    ap.add_argument("--titles", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    Path(args.db).unlink(missing_ok=True)
    conn = connect(args.db)
    create_schema(conn)
    borrowers = [
        (i, f"2300{i:06d}", LAST[i % 10], FIRST[(i // 10) % 10],
         f"{FIRST[(i // 10) % 10].lower()}.{LAST[i % 10].lower()}{i}@example.org")
        for i in range(1, 3001)
    ]
    conn.executemany("INSERT INTO borrowers VALUES (?,?,?,?,?)", borrowers)
    conn.executemany(
        "INSERT INTO user_permissions VALUES (?,?)",
        [(1, "plugins_tool"), (1, "acquisition"), (2, "circulate")],
    )
    names, shares = list(PROFILES), np.array([v[0] for v in PROFILES.values()])
    reserve_id, issue_id, itemnumber = 1, 1, 1
    for bib in range(1, args.titles + 1):
        profile = names[rng.choice(len(names), p=shares / shares.sum())]
        itype = PROFILES[profile][1] if rng.random() > 0.01 else None  # 1% missing item type
        lam, first_week = demand_curve(rng, profile)
        # The library bought roughly enough copies for normal demand, not for peaks.
        normal = float(np.median(lam[lam > 0])) if (lam > 0).any() else 0.1
        holdable = max(1, round(normal * 3 * rng.uniform(1.0, 1.8)))
        if profile == "bestseller":
            holdable = int(rng.integers(1, 4))
        created = cal.week_start(max(first_week - 2, 0)) if first_week else cal.START
        if first_week == 0 and rng.random() < 0.3:
            created = cal.START - timedelta(days=int(rng.integers(30, 3000)))
        conn.execute(
            "INSERT INTO biblio VALUES (?,?,?,?)",
            (bib, f"Simulated title {bib} ({profile})", f"Author {bib % 97}", created.isoformat()),
        )
        not_for_loan_title = rng.random() < 0.01
        for _ in range(holdable):
            conn.execute(
                "INSERT INTO items (itemnumber, biblionumber, itype, notforloan) VALUES (?,?,?,?)",
                (itemnumber, bib, itype, 1 if not_for_loan_title else 0),
            )
            itemnumber += 1
        if rng.random() < 0.1:  # an extra withdrawn copy that must not be counted
            conn.execute(
                "INSERT INTO items (itemnumber, biblionumber, itype, withdrawn) VALUES (?,?,?,1)",
                (itemnumber, bib, itype),
            )
            itemnumber += 1
        events, active = simulate_title(rng, lam, 0 if not_for_loan_title else holdable)
        for hold in events:
            who = int(rng.integers(1, 3001))
            if "filled" in hold:
                conn.execute(
                    "INSERT INTO old_reserves (reserve_id, borrowernumber, reservedate, "
                    "biblionumber, found, timestamp) VALUES (?,?,?,?,'F',?)",
                    (reserve_id, who, hold["placed"].isoformat(), bib, hold["filled"].isoformat()),
                )
                ret = hold["filled"] + timedelta(days=21)
                conn.execute(
                    "INSERT INTO old_issues VALUES (?,?,?,?,?)",
                    (issue_id, who, itemnumber - 1, hold["filled"].isoformat(),
                     ret.isoformat() if ret < cal.END else None),
                )
                issue_id += 1
            else:
                conn.execute(
                    "INSERT INTO old_reserves (reserve_id, borrowernumber, reservedate, "
                    "biblionumber, cancellationdate, timestamp) VALUES (?,?,?,?,?,?)",
                    (reserve_id, who, hold["placed"].isoformat(), bib,
                     hold["cancelled"].isoformat(), hold["cancelled"].isoformat()),
                )
            reserve_id += 1
        for prio, hold in enumerate(active, start=1):
            conn.execute(
                "INSERT INTO reserves (reserve_id, borrowernumber, reservedate, biblionumber, "
                "priority) VALUES (?,?,?,?,?)",
                (reserve_id, int(rng.integers(1, 3001)), hold["placed"].isoformat(), bib, prio),
            )
            reserve_id += 1
    for order, bib in enumerate(rng.choice(np.arange(1, args.titles + 1), 25, replace=False), 1):
        conn.execute(
            "INSERT INTO aqorders (ordernumber, biblionumber, basketno, quantity) VALUES (?,?,?,1)",
            (order, int(bib), 1),
        )
    conn.commit()
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("biblio", "items", "reserves", "old_reserves", "old_issues", "aqorders")}
    conn.close()
    print("Generated simulated Koha data:", counts)


if __name__ == "__main__":
    main()
