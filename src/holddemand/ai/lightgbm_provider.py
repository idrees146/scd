"""LightGBM quantile models (10%, 50%, 90%) behind the ForecastProvider interface."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from holddemand.ai import features
from holddemand.ai.sba import sba_path
from holddemand.domain import ForecastResult, ProviderError, Snapshot

QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
PARAMS = {
    "objective": "quantile", "learning_rate": 0.05, "num_leaves": 31,
    "min_data_in_leaf": 50, "feature_fraction": 0.9, "bagging_fraction": 0.8,
    "bagging_freq": 1, "verbose": -1, "num_threads": 4,
    "deterministic": True, "force_row_wise": True,
}
ROUNDS = 200


@dataclass
class QuantileModels:
    """Three boosters and the version label written into every log line."""

    boosters: dict[str, lgb.Booster]
    version: str

    def save(self, folder: str | Path) -> None:
        """Write one text file per quantile plus a small JSON with the version."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for key, booster in self.boosters.items():
            booster.save_model(str(folder / f"{self.version}_{key}.txt"))
        (folder / "active.json").write_text(json.dumps({"version": self.version}))

    @classmethod
    def load(cls, folder: str | Path) -> QuantileModels:
        """Load the active model version or raise ProviderError('model_missing')."""
        folder = Path(folder)
        try:
            version = json.loads((folder / "active.json").read_text())["version"]
            boosters = {
                k: lgb.Booster(model_file=str(folder / f"{version}_{k}.txt")) for k in QUANTILES
            }
        except (OSError, KeyError, ValueError, lgb.basic.LightGBMError) as exc:
            raise ProviderError("model_missing", f"cannot load model from {folder}") from exc
        return cls(boosters, version)


def train(snap: Snapshot, horizon: int, seed: int = 1, version: str | None = None):
    """Train the three quantile models on every origin in the snapshot."""
    x, y = features.training_set(snap, horizon)
    boosters = {}
    for key, alpha in QUANTILES.items():
        params = {**PARAMS, "alpha": alpha, "seed": seed}
        data = lgb.Dataset(x, y, feature_name=features.FEATURES, categorical_feature=["itype"])
        boosters[key] = lgb.train(params, data, num_boost_round=ROUNDS)
    return QuantileModels(boosters, version or f"lgbm-w{snap.n_weeks}-s{seed}")


def predict(models: QuantileModels, snap: Snapshot, horizon: int) -> dict[str, np.ndarray]:
    """Return low, median and high arrays of shape (n_titles, horizon), sorted and non negative."""
    t = snap.n_weeks
    sba_t = sba_path(snap.new_holds, snap.first_week)[:, t]
    out = {k: np.zeros((len(snap.biblionumbers), horizon)) for k in QUANTILES}
    for h in range(1, horizon + 1):
        x = features.matrix(snap, t, h, sba_t)
        for key, booster in models.boosters.items():
            out[key][:, h - 1] = booster.predict(x)
    stacked = np.sort(np.clip(np.stack([out["low"], out["median"], out["high"]]), 0, None), axis=0)
    return {"low": stacked[0], "median": stacked[1], "high": stacked[2]}


class LightGBMProvider:
    """The AI provider. Loads the model lazily so a missing file is a handled error."""

    name = "lightgbm"

    def __init__(self, model_dir: str | Path, models: QuantileModels | None = None):
        self.model_dir = Path(model_dir)
        self._models = models

    def forecast(self, snapshot: Snapshot, horizon: int) -> ForecastResult:
        """Predict with the active model version."""
        started = time.perf_counter()
        models = self._models or QuantileModels.load(self.model_dir)
        q = predict(models, snapshot, horizon)
        return ForecastResult(
            q["median"], q["low"], q["high"], self.name, models.version,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
