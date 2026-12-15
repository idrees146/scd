"""The traditional method: a Python copy of Koha's Hold Ratios report (circ/reserveratios.pl).

Kept unchanged by the plugin. Used as method M0 in the evaluation and as the screen the
librarian falls back to when the plugin is off.
"""

from __future__ import annotations

import math
import sqlite3

REPORT_SQL = """
SELECT r.biblionumber, COUNT(DISTINCT r.reserve_id) AS reservecount,
       (SELECT COUNT(*) FROM items i WHERE i.biblionumber = r.biblionumber AND i.notforloan = 0
         AND i.damaged = 0 AND i.itemlost = 0 AND i.withdrawn = 0) AS itemcount
FROM reserves r
WHERE r.suspend = 0
GROUP BY r.biblionumber
"""


def hold_ratios(conn: sqlite3.Connection, ratio: float | None = None) -> list[dict]:
    """Return titles whose current holds per holdable copy are at or above the ratio."""
    if ratio is None:
        row = conn.execute(
            "SELECT value FROM systempreferences WHERE variable='HoldRatioDefault'"
        ).fetchone()
        ratio = float(row["value"]) if row else 3.0
    ratio = ratio if ratio > 0 else 1.0  # same guard as reserveratios.pl lines 74-78
    out = []
    for r in conn.execute(REPORT_SQL):
        items = r["itemcount"]
        if items == 0:
            continue  # Koha's LEFT JOIN plus WHERE drops these titles (limitation L4)
        if r["reservecount"] / items >= ratio:
            out.append({
                "biblionumber": r["biblionumber"], "holds": r["reservecount"], "items": items,
                "ratio": round(r["reservecount"] / items, 2),
                "copies_to_buy": math.ceil(r["reservecount"] / ratio - items),
            })
    return sorted(out, key=lambda d: -d["ratio"])
