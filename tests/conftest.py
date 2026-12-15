"""Shared fixtures: a tiny hand made Koha database and a fast fake provider."""

from __future__ import annotations

import numpy as np
import pytest

from holddemand.config import settings as cfg
from holddemand.data import calendar as cal
from holddemand.data.db import connect, create_schema
from holddemand.domain import ForecastResult
from holddemand.service import audit

ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
__import__('sys').path.insert(0, str(ROOT / 'scripts'))


@pytest.fixture
def settings(tmp_path):
    s = cfg.load()
    return s.with_changes(db_path=":memory:", log_path=str(tmp_path / "audit.log"),
                          model_dir=str(tmp_path / "models"), timeout_seconds=2)


@pytest.fixture
def conn(settings):
    c = connect(":memory:")
    create_schema(c)
    audit.setup(settings.log_path)
    c.executemany("INSERT INTO borrowers VALUES (?,?,?,?,?)", [
        (1, "23000001", "Librarian", "Lena", "lena@example.org"),
        (2, "23000002", "Clerk", "Carl", "carl@example.org"),
        (10, "23000010", "Patron", "Secret", "secret.patron@example.org"),
    ])
    c.executemany("INSERT INTO user_permissions VALUES (?,?)",
                  [(1, "plugins_tool"), (1, "acquisition"), (2, "circulate")])
    titles = [  # biblionumber, itype, holdable copies, weekly holds pattern
        (1, "BOOK", 2, [1, 0, 2, 1]),
        (2, "TEXTBOOK", 3, [0, 0, 0, 5]),
        (3, "NEWFIC", 1, [3, 4, 5, 6]),
        (4, None, 1, [1, 1, 0, 0]),          # missing item type
        (5, "DVD", 0, [2, 2, 2, 2]),          # no loanable copy
    ]
    item = 1
    rid = 1
    for bib, itype, copies, pattern in titles:
        c.execute("INSERT INTO biblio VALUES (?,?,?,?)",
                  (bib, f"Title {bib}", "A", cal.START.isoformat()))
        for _ in range(max(copies, 1)):
            c.execute("INSERT INTO items (itemnumber, biblionumber, itype, notforloan) "
                      "VALUES (?,?,?,?)", (item, bib, itype, 1 if copies == 0 else 0))
            item += 1
        for w in range(cal.N_WEEKS):
            for _ in range(pattern[w % 4]):
                day = cal.week_start(w).isoformat()
                c.execute("INSERT INTO old_reserves (reserve_id, borrowernumber, reservedate, "
                          "biblionumber, found, timestamp) VALUES (?,10,?,?,'F',?)",
                          (rid, day, bib, day))
                rid += 1
    for bib, n in ((3, 9), (2, 2)):
        for _ in range(n):
            c.execute("INSERT INTO reserves (reserve_id, borrowernumber, reservedate, "
                      "biblionumber) VALUES (?,10,?,?)",
                      (rid, cal.week_start(cal.N_WEEKS - 1).isoformat(), bib))
            rid += 1
    c.commit()
    yield c
    c.close()


class FakeProvider:
    """Mock AI provider. Returns fixed values or misbehaves on purpose."""

    name = "fake"

    def __init__(self, value=1.0, width=1.0, mode="ok", delay=0.0):
        self.value, self.width, self.mode, self.delay = value, width, mode, delay
        self.calls = 0

    def forecast(self, snap, horizon):
        import time

        from holddemand.domain import ProviderError
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.mode == "down":
            raise ProviderError("model_unavailable", "service not reachable")
        if self.mode == "auth":
            raise ProviderError("auth_failed", "invalid credentials")
        if self.mode == "crash":
            raise RuntimeError("unexpected crash")
        n = len(snap.biblionumbers)
        med = np.full((n, horizon), float(self.value))
        if self.mode == "malformed":
            return ForecastResult(med[:, :1], med, med, self.name, "fake-1")
        if self.mode == "nan":
            med[:] = np.nan
        if self.mode == "negative":
            med[:] = -3.0
        if self.mode == "huge_one":
            med[0, :] = 1e6
        low, high = np.clip(med - self.width / 2, 0, None), med + self.width / 2
        if self.mode == "huge_one":
            high[0, :] = 1e6
        return ForecastResult(med, low, high, self.name, "fake-1", latency_ms=1.0)


@pytest.fixture
def fake():
    return FakeProvider


@pytest.fixture(scope="session")
def sim(tmp_path_factory):
    """A small simulated library (150 titles, seed 7) and a model trained on it."""
    import generate_data
    from holddemand.ai import lightgbm_provider as lgbm
    from holddemand.data.extractor import DemandExtractor
    db = tmp_path_factory.mktemp("sim") / "sim.db"
    generate_data.main(["--db", str(db), "--titles", "150", "--seed", "7"])
    conn = connect(db)
    snap = DemandExtractor(conn).extract()
    models = lgbm.train(snap.upto(148), 8, seed=1)
    yield conn, snap, models
    conn.close()
