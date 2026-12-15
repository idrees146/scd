"""Privacy (AI-03, TC-24) and secret handling (TC-25, TC-33) checks."""

import re
import subprocess
from pathlib import Path

from holddemand.config import settings as cfg
from holddemand.data import extractor
from holddemand.data.db import create_schema

ROOT = Path(__file__).resolve().parents[2]
PATRON_COLUMNS = ("borrowernumber", "cardnumber", "surname", "firstname", "email")


def test_extractor_never_selects_patron_columns():
    for sql in extractor.QUERIES:
        for col in PATRON_COLUMNS:
            assert col not in sql.lower()


def test_plugin_tables_have_no_patron_columns(conn):
    create_schema(conn)
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'hd_%'")]
    assert len(tables) == 6
    for t in tables:
        cols = {r[1] for r in conn.execute(f"PRAGMA table_info({t})")}
        assert not cols & set(PATRON_COLUMNS), t


def test_tc33_no_secrets_in_repository():
    pattern = re.compile(r"(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}", re.I)
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split()
    hits = [f for f in files if f.endswith((".py", ".json", ".toml", ".txt", ".md", ".example"))
            and pattern.search((ROOT / f).read_text(encoding="utf-8", errors="ignore"))]
    assert hits == []


def test_tc25_token_read_from_environment_and_hidden(monkeypatch):
    monkeypatch.setenv("HD_SERVICE_TOKEN", "wrong-key-123456")
    s = cfg.load()
    assert s.service_token == "wrong-key-123456"
    assert "wrong-key" not in repr(s)


def test_remote_service_url_is_refused():
    import pytest
    s = cfg.load()
    with pytest.raises(cfg.SettingsError, match="local"):
        s.with_changes(service_url="https://api.example.com/forecast")
