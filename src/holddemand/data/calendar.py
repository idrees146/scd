"""Week arithmetic shared by the generator, the extractor and the evaluation."""

from __future__ import annotations

from datetime import date, timedelta

# The simulated "today" is Tuesday 15 Dec 2026. The nightly run uses complete weeks only,
# so the last complete week ends on Sunday 13 Dec 2026.
END = date(2026, 12, 14)
N_WEEKS = 156
START = END - timedelta(weeks=N_WEEKS)


def week_index(day: date | str) -> int:
    """Return the 0 based week number of a date counted from START."""
    if isinstance(day, str):
        day = date.fromisoformat(day[:10])
    return (day - START).days // 7


def week_start(index: int) -> date:
    """Return the Monday that starts week number index."""
    return START + timedelta(weeks=int(index))


def iso_week(index: int) -> str:
    """Return the ISO week label, for example 2026-W50, of week number index."""
    year, week, _ = week_start(index).isocalendar()
    return f"{year}-W{week:02d}"
