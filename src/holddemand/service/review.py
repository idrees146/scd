"""Librarian decisions on recommendations (FR-05, FR-06). Never creates an order."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

from holddemand.rules.validator import ValidationError, clean_reason
from holddemand.service import audit

ACQ_URL = "/cgi-bin/koha/acqui/neworderempty.pl?biblionumber={bib}"
ACTIONS = ("accepted", "changed", "rejected")


class PermissionDeniedError(PermissionError):
    """The staff member lacks the plugins_tool permission."""


def has_permission(conn: sqlite3.Connection, staff: int, code: str = "plugins_tool") -> bool:
    """Return True if the staff member holds the permission code."""
    row = conn.execute(
        "SELECT 1 FROM user_permissions WHERE borrowernumber=? AND code=?", (staff, code)
    ).fetchone()
    return row is not None


def decide(conn: sqlite3.Connection, recommendation_id: int, reviewer: int, action: str,
           quantity: int | None = None, reason: str | None = None,
           confirmed: bool = False) -> dict:
    """Store one decision and return where the librarian goes next."""
    if not has_permission(conn, reviewer):
        audit.event("access_denied", reviewer_id=reviewer, recommendation_id=recommendation_id)
        raise PermissionDeniedError("plugins_tool permission required")
    rec = conn.execute(
        "SELECT * FROM hd_recommendation WHERE recommendation_id=?", (recommendation_id,)
    ).fetchone()
    if rec is None:
        raise ValidationError(f"recommendation {recommendation_id} does not exist")
    if action not in ACTIONS:
        raise ValidationError(f"action must be one of {ACTIONS}")
    if rec["status"] == "blocked" and action != "rejected":
        raise ValidationError("a blocked recommendation can only be rejected")
    reason = clean_reason(reason)
    if action == "rejected" and not reason:
        raise ValidationError("a reason is required to reject")
    if action == "changed" and (quantity is None or not 0 <= quantity <= 50):
        raise ValidationError("changed needs a quantity between 0 and 50")
    if action == "accepted":
        if rec["status"] == "needs_review" and not confirmed:
            raise ValidationError("needs_review: change the quantity or confirm you checked it")
        quantity = rec["copies_recommended"]
    conn.execute(
        "INSERT INTO hd_review (recommendation_id, reviewer, action, quantity, reason, "
        "reviewed_at) VALUES (?,?,?,?,?,?)",
        (recommendation_id, reviewer, action, quantity if action != "rejected" else None,
         reason, datetime.now(UTC).isoformat(timespec="seconds")),
    )
    conn.commit()
    audit.event("review", recommendation_id=recommendation_id, reviewer_id=reviewer,
                action=action, quantity=quantity)
    nxt = ACQ_URL.format(bib=rec["biblionumber"]) if action != "rejected" else None
    return {"action": action, "quantity": quantity, "next": nxt}
