"""DemandExtractor: build the weekly snapshot from Koha core tables (read only).

Only the columns in the queries below are read. No query selects a patron column
(borrowernumber, cardnumber, names, email); tests/unit/test_privacy.py enforces this.
"""

from __future__ import annotations

import sqlite3

import numpy as np

from holddemand.data import calendar as cal
from holddemand.domain import Snapshot

TITLES_SQL = """
SELECT b.biblionumber, b.datecreated,
       (SELECT i.itype FROM items i WHERE i.biblionumber = b.biblionumber
         AND i.itype IS NOT NULL GROUP BY i.itype ORDER BY COUNT(*) DESC LIMIT 1) AS itype,
       (SELECT COUNT(*) FROM items i WHERE i.biblionumber = b.biblionumber AND i.notforloan = 0
         AND i.damaged = 0 AND i.itemlost = 0 AND i.withdrawn = 0) AS holdable,
       (SELECT COALESCE(SUM(o.quantity - o.quantityreceived), 0) FROM aqorders o
         WHERE o.biblionumber = b.biblionumber AND o.datecancellationprinted IS NULL) AS pending
FROM biblio b ORDER BY b.biblionumber
"""
HOLDS_SQL = """
SELECT biblionumber, reservedate, NULL AS ended FROM reserves
UNION ALL
SELECT biblionumber, reservedate, timestamp AS ended FROM old_reserves
WHERE biblionumber IS NOT NULL
"""
CHECKOUTS_SQL = """
SELECT i.biblionumber, o.issuedate FROM old_issues o JOIN items i ON i.itemnumber = o.itemnumber
"""
QUERIES = (TITLES_SQL, HOLDS_SQL, CHECKOUTS_SQL)


class DemandExtractor:
    """Read and aggregate; knows nothing about models (Assignment 1, Table 14)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def extract(self, end_week: int = cal.N_WEEKS) -> Snapshot:
        """Return weekly counts for weeks 0 to end_week minus 1 for every title."""
        titles = self.conn.execute(TITLES_SQL).fetchall()
        bibs = np.array([r["biblionumber"] for r in titles], dtype=int)
        pos = {b: k for k, b in enumerate(bibs)}
        shape = (len(bibs), end_week)
        new_holds, checkouts = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)
        starts, ends = np.zeros(shape, dtype=int), np.zeros(shape, dtype=int)
        first = np.array([max(cal.week_index(r["datecreated"]), 0) for r in titles], dtype=int)
        for row in self.conn.execute(HOLDS_SQL):
            k, w = pos[row["biblionumber"]], cal.week_index(row["reservedate"])
            if 0 <= w < end_week:
                new_holds[k, w] += 1
                starts[k, w] += 1
                first[k] = min(first[k], w)
                e = cal.week_index(row["ended"]) if row["ended"] else None
                if e is not None and e < end_week:
                    ends[k, e] += 1
        for row in self.conn.execute(CHECKOUTS_SQL):
            w = cal.week_index(row["issuedate"])
            if 0 <= w < end_week:
                checkouts[pos[row["biblionumber"]], w] += 1
        active = np.cumsum(starts, axis=1) - np.cumsum(ends, axis=1)
        return Snapshot(
            biblionumbers=bibs,
            itypes=[r["itype"] for r in titles],
            holdable=np.array([r["holdable"] for r in titles], dtype=int),
            pending=np.array([r["pending"] for r in titles], dtype=int),
            first_week=np.minimum(first, end_week),
            new_holds=new_holds,
            checkouts=checkouts,
            active_holds=active,
        )
