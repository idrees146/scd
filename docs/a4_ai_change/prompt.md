Tool: Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), a fresh agent with read only access to the repository, 20 December 2026.

Exact prompt:

You are helping with a Python project at: /home/batman/Documents/7Th Semester/Software construction and Development/Assignments/assignment 3/koha_hold_demand

Read src/holddemand/ai/lightgbm_provider.py, src/holddemand/ai/features.py and src/holddemand/ai/sba.py. Do NOT edit, create or delete any file, and do not run git. Read only.

Weakness recorded in our Assignment 3 error analysis (error type 4, risk R12): the LightGBM forecaster systematically under forecasts weekly new holds per title. Its bias was minus 0.32 holds per title week, while SBA's bias was plus 0.03. The cause we recorded: the median (alpha 0.5) quantile objective under forecasts skewed, mostly zero counts; for intermittent demand the median is often 0 even when demand exists.

Task: change lightgbm_provider.py so the central forecast ("median" field of ForecastResult) is an unbiased estimate of the expected weekly count, while keeping:
- the ForecastProvider interface and ForecastResult fields unchanged (median, low, high arrays of shape (n_titles, horizon)),
- the 10% and 90% quantile models for the 80% range,
- low <= median <= high and non negative output,
- deterministic training (same seed gives the same model),
- the saved model file layout readable by QuantileModels.load (one text file per key plus active.json).

Reply with: (1) a unified diff against the current file, and (2) at most 5 short lines explaining the change. Nothing else.
