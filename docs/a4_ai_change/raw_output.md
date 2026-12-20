(1) Diff

```diff
--- a/src/holddemand/ai/lightgbm_provider.py
+++ b/src/holddemand/ai/lightgbm_provider.py
@@ -1,3 +1,3 @@
-"""LightGBM quantile models (10%, 50%, 90%) behind the ForecastProvider interface."""
+"""LightGBM Poisson mean model plus 10% and 90% quantile models behind ForecastProvider."""
 
 from __future__ import annotations
@@ -14,7 +14,9 @@
 from holddemand.ai.sba import sba_path
 from holddemand.domain import ForecastResult, ProviderError, Snapshot
 
-QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
+# Model keys. "median" keeps its name (ForecastResult field and file layout) but alpha None
+# means a Poisson mean model: the median of intermittent counts is often 0, the mean is not.
+QUANTILES = {"low": 0.1, "median": None, "high": 0.9}
 PARAMS = {
     "objective": "quantile", "learning_rate": 0.05, "num_leaves": 31,
     "min_data_in_leaf": 50, "feature_fraction": 0.9, "bagging_fraction": 0.8,
@@ -56,9 +58,12 @@
 def train(snap: Snapshot, horizon: int, seed: int = 1, version: str | None = None):
-    """Train the three quantile models on every origin in the snapshot."""
+    """Train the mean model and the two quantile models on every snapshot origin."""
     x, y = features.training_set(snap, horizon)
     boosters = {}
     for key, alpha in QUANTILES.items():
-        params = {**PARAMS, "alpha": alpha, "seed": seed}
+        if alpha is None:  # central forecast: expected weekly count
+            params = {**PARAMS, "objective": "poisson", "seed": seed}
+        else:
+            params = {**PARAMS, "alpha": alpha, "seed": seed}
         data = lgb.Dataset(x, y, feature_name=features.FEATURES, categorical_feature=["itype"])
         boosters[key] = lgb.train(params, data, num_boost_round=ROUNDS)
-    return QuantileModels(boosters, version or f"lgbm-w{snap.n_weeks}-s{seed}")
+    return QuantileModels(boosters, version or f"lgbm-pois-w{snap.n_weeks}-s{seed}")
@@ -73,8 +78,11 @@
         x = features.matrix(snap, t, h, sba_t)
         for key, booster in models.boosters.items():
             out[key][:, h - 1] = booster.predict(x)
-    stacked = np.sort(np.clip(np.stack([out["low"], out["median"], out["high"]]), 0, None), axis=0)
-    return {"low": stacked[0], "median": stacked[1], "high": stacked[2]}
+    # Keep the mean as the centre (a 3 way sort could swap it with a quantile and bring the
+    # bias back); fix crossing quantiles, then widen the range so it always holds the mean.
+    mean = np.clip(out["median"], 0, None)
+    low, high = np.sort(np.clip(np.stack([out["low"], out["high"]]), 0, None), axis=0)
+    return {"low": np.minimum(low, mean), "median": mean, "high": np.maximum(high, mean)}
 
 
 class LightGBMProvider:
```

(2) What changed
- The "median" booster now trains with LightGBM's `poisson` objective instead of the alpha 0.5 quantile. It estimates the expected count, so the R12 bias goes away; it uses a log link, so output is never negative.
- The 10% and 90% quantile models, the seed and deterministic params, and the save/load layout (`{version}_{low|median|high}.txt` plus `active.json`) are unchanged.
- `predict` no longer sorts all three outputs. For a title that is mostly zeros the mean can be above q90, and a sort would swap them and bring the bias back. Now only low and high are sorted, then clamped around the mean, so low <= median <= high still holds.
- The default version label is now `lgbm-pois-...`, so logs and saved files don't mix up old and new models.
- Not tested, because the task was read only. Rerun the error analysis to confirm the bias is near 0.
