"""Choose a provider from a setting. Adding a provider means one new line here."""

from __future__ import annotations

from holddemand.ai.base import ForecastProvider
from holddemand.ai.lightgbm_provider import LightGBMProvider
from holddemand.ai.sba import SBAProvider
from holddemand.config.settings import Settings


def make_provider(settings: Settings) -> ForecastProvider:
    """Return the configured provider; SBA when the AI feature flag is off (TC-08)."""
    if not settings.ai_enabled or settings.provider == "sba":
        return SBAProvider()
    return LightGBMProvider(settings.model_dir)
