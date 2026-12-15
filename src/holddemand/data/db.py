"""Database access: one place that opens connections and creates tables."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")
PLUGIN_CLASS = "Koha::Plugin::HoldDemand"


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the simulated Koha database with foreign keys switched on."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    """Create core and plugin tables if they do not exist (plugin install())."""
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    conn.execute(
        "INSERT OR IGNORE INTO systempreferences (variable, value) VALUES ('HoldRatioDefault', '3')"
    )
    conn.commit()


def retrieve_data(conn: sqlite3.Connection) -> dict[str, str]:
    """Return all plugin settings stored in plugin_data (like Koha::Plugins::Base)."""
    rows = conn.execute(
        "SELECT plugin_key, plugin_value FROM plugin_data WHERE plugin_class = ?", (PLUGIN_CLASS,)
    ).fetchall()
    return {r["plugin_key"]: r["plugin_value"] for r in rows}


def store_data(conn: sqlite3.Connection, values: dict[str, str]) -> None:
    """Save plugin settings in plugin_data."""
    conn.executemany(
        "INSERT OR REPLACE INTO plugin_data (plugin_class, plugin_key, plugin_value) "
        "VALUES (?, ?, ?)",
        [(PLUGIN_CLASS, k, str(v)) for k, v in values.items()],
    )
    conn.commit()
