"""Load plugin settings from config/default.json, plugin_data rows and environment variables.

Order of precedence (last wins): default.json, plugin_data table, environment.
Secrets are only ever read from the environment and are never logged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FILE = ROOT / "config" / "default.json"
ALLOWED_PROVIDERS = ("lightgbm", "sba")


class SettingsError(ValueError):
    """Raised when a setting is missing or outside its allowed range."""


@dataclass(frozen=True)
class Settings:
    """All tunable values of the plugin in one immutable object."""

    db_path: str
    provider: str
    ai_enabled: bool
    horizon_weeks: int
    target_ratios: dict[str, float]
    min_history_weeks: int
    width_factor: float
    width_offset: float
    timeout_seconds: float
    max_output_factor: float
    max_rejected_share: float
    loan_weeks: int
    max_copies_per_title: int
    retention_months: int
    model_dir: str
    log_path: str
    service_url: str = "local"
    service_token: str | None = field(default=None, repr=False)

    def target_for(self, itype: str | None) -> float:
        """Return the target hold ratio for an item type (FR-03)."""
        return float(self.target_ratios.get(itype or "", self.target_ratios["default"]))

    def with_changes(self, **changes) -> Settings:
        """Return a validated copy with some values changed (used by tests)."""
        return validate(replace(self, **changes))


def validate(s: Settings) -> Settings:
    """Check ranges; raise SettingsError with a clear message."""
    if s.provider not in ALLOWED_PROVIDERS:
        raise SettingsError(f"provider must be one of {ALLOWED_PROVIDERS}, got {s.provider!r}")
    if not 4 <= s.horizon_weeks <= 12:
        raise SettingsError("horizon_weeks must be between 4 and 12")
    if "default" not in s.target_ratios or any(v <= 0 for v in s.target_ratios.values()):
        raise SettingsError("target_ratios needs a positive 'default' value")
    if s.timeout_seconds <= 0:
        raise SettingsError("timeout_seconds must be positive")
    if s.service_url not in ("local",) and not s.service_url.startswith("http://localhost"):
        raise SettingsError("service_url must be local; a remote service needs an administrator")
    return s


def load(db_overrides: dict[str, str] | None = None, path: Path = DEFAULT_FILE) -> Settings:
    """Build Settings from the JSON file, optional plugin_data rows and the environment."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, raw in (db_overrides or {}).items():
        if key in data:
            data[key] = json.loads(raw) if raw[:1] in "[{0123456789tf" else raw
    if os.environ.get("HD_DB_PATH"):
        data["db_path"] = os.environ["HD_DB_PATH"]
    if os.environ.get("HD_PROVIDER"):
        data["provider"] = os.environ["HD_PROVIDER"]
    data["service_token"] = os.environ.get("HD_SERVICE_TOKEN") or None
    return validate(Settings(**data))
