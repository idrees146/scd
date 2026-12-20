"""LightGBM Poisson mean model plus 10% and 90% quantile models behind ForecastProvider."""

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

# Model keys. "median" keeps its name (ForecastResult field and file layout) but alpha None
# means a Poisson mean model: the median of intermittent counts is often 0, the mean is not.
QUANTILES = {"low": 0.1, "median": None, "high": 0.9}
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
        """Load the active model version or raise ProviderError (model_missing, model_outdated)."""
        folder = Path(folder)
        try:
            version = json.loads((folder / "active.json").read_text())["version"]
            boosters = {
                k: lgb.Booster(model_file=str(folder / f"{version}_{k}.txt")) for k in QUANTILES
            }
        except (OSError, KeyError, ValueError, lgb.basic.LightGBMError) as exc:
            raise ProviderError("model_missing", f"cannot load model from {folder}") from exc
        central = boosters["median"].dump_model().get("objective", "")
        if not central.startswith("poisson"):  # D-03: a V1 model would bring the R12 bias back
            raise ProviderError("model_outdated", f"central model is {central!r}; retrain")
        return cls(boosters, version)


def train(snap: Snapshot, horizon: int, seed: int = 1, version: str | None = None):
    """Train the mean model and the two quantile models on every snapshot origin (FR01, R12)."""
    x, y = features.training_set(snap, horizon)
    boosters = {}
    for key, alpha in QUANTILES.items():
        if alpha is None:  # central forecast: expected weekly count
            params = {**PARAMS, "objective": "poisson", "seed": seed}
        else:
            params = {**PARAMS, "alpha": alpha, "seed": seed}
        data = lgb.Dataset(x, y, feature_name=features.FEATURES, categorical_feature=["itype"])
        boosters[key] = lgb.train(params, data, num_boost_round=ROUNDS)
    return QuantileModels(boosters, version or f"lgbm-pois-w{snap.n_weeks}-s{seed}")


def predict(models: QuantileModels, snap: Snapshot, horizon: int) -> dict[str, np.ndarray]:
    """Return low, median and high arrays of shape (n_titles, horizon), sorted and non negative."""
    t = snap.n_weeks
    sba_t = sba_path(snap.new_holds, snap.first_week)[:, t]
    out = {k: np.zeros((len(snap.biblionumbers), horizon)) for k in QUANTILES}
    for h in range(1, horizon + 1):
        x = features.matrix(snap, t, h, sba_t)
        for key, booster in models.boosters.items():
            out[key][:, h - 1] = booster.predict(x)
    # Keep the mean as the centre (a 3 way sort could swap it with a quantile and bring the
    # bias back); fix crossing quantiles, then widen the range so it always holds the mean.
    mean = np.clip(out["median"], 0, None)
    low, high = np.sort(np.clip(np.stack([out["low"], out["high"]]), 0, None), axis=0)
    return {"low": np.minimum(low, mean), "median": mean, "high": np.maximum(high, mean)}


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
