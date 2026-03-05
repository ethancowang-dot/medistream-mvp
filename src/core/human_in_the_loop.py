"""Human-in-the-Loop (HITL) — Approval queue for high-risk decisions.

Implements the human-in-the-loop fallback pattern:
- Agent flags uncertain or high-risk claims for human review
- Cases are queued with full context (patient data, agent reasoning)
- Human reviewers can approve/deny/escalate from the dashboard
- Decisions are logged for audit trail

Demonstrates JD requirement:
"Design fault-tolerant systems with observability, retries, and human-in-the-loop fallbacks."
"""

import json
import logging
import uuid
from datetime import datetime, UTC

logger = logging.getLogger("medistream.hitl")

# In-memory review queue (in production, this would be a database table)
_review_queue: list[dict] = []
_review_history: list[dict] = []


def flag_for_review(
    case_type: str,
    description: str,
    patient_id: str | None = None,
    agent_messages: list[dict] | None = None,
    priority: str = "normal",
) -> str:
    """Flag a case for human review.

    Args:
        case_type: Type of review needed (agent_decision, claim_review, etc.).
        description: Description/reasoning for why review is needed.
        patient_id: Optional patient ID.
        agent_messages: Optional list of agent messages as context.
        priority: Review priority (urgent, high, normal, low).

    Returns:
        Review ID for tracking.
    """
    review_id = str(uuid.uuid4())[:8]

    review_item = {
        "review_id": review_id,
        "case_type": case_type,
        "description": description,
        "patient_id": patient_id,
        "agent_context": agent_messages or [],
        "priority": priority,
        "status": "pending",
        "created_at": datetime.now(UTC).isoformat(),
        "reviewed_at": None,
        "reviewer_notes": None,
        "decision": None,
    }

    _review_queue.append(review_item)
    logger.info(
        f"🔍 Case flagged for review: {review_id} | Type: {case_type} | Priority: {priority}"
    )

    return review_id


def get_pending_reviews() -> list[dict]:
    """Get all pending review items.

    Returns:
        List of pending review items, sorted by priority.
    """
    priority_order = {"urgent": 0, "high": 1, "normal": 2, "low": 3}
    pending = [r for r in _review_queue if r["status"] == "pending"]
    pending.sort(key=lambda r: priority_order.get(r.get("priority", "normal"), 2))
    return pending


def process_review(review_id: str, approved: bool, notes: str = "") -> dict:
    """Process a human review decision.

    Args:
        review_id: The review item ID.
        approved: Whether the case is approved.
        notes: Reviewer's notes.

    Returns:
        Updated review item.
    """
    for review in _review_queue:
        if review["review_id"] == review_id:
            review["status"] = "approved" if approved else "denied"
            review["decision"] = "approved" if approved else "denied"
            review["reviewed_at"] = datetime.now(UTC).isoformat()
            review["reviewer_notes"] = notes

            # Move to history
            _review_history.append(review.copy())

            logger.info(
                f"✅ Review {review_id} {'approved' if approved else 'denied'}: {notes[:100]}"
            )

            # If this was a claim review, update the claim status
            if review.get("patient_id") and review.get("case_type") == "claim_review":
                _update_claim_status(review)

            return review

    logger.warning(f"⚠️  Review {review_id} not found")
    return {"error": f"Review {review_id} not found"}


def _update_claim_status(review: dict):
    """Update claim status based on review decision."""
    try:
        from src.data.models import Claim
        from src.database import get_session_factory

        SessionFactory = get_session_factory()
        session = SessionFactory()

        try:
            claims = (
                session.query(Claim)
                .filter(Claim.patient_synthea_id == review["patient_id"])
                .filter(Claim.status == "review")
                .all()
            )

            new_status = "approved" if review["decision"] == "approved" else "denied"
            for claim in claims:
                claim.status = new_status

            session.commit()
            logger.info(f"Updated {len(claims)} claims to '{new_status}'")
        finally:
            session.close()
    except Exception as e:
        logger.error(f"Failed to update claim status: {e}")


def get_review_stats() -> dict:
    """Get review queue statistics.

    Returns:
        Dict with queue stats for the dashboard.
    """
    pending = [r for r in _review_queue if r["status"] == "pending"]
    approved = len([r for r in _review_history if r.get("decision") == "approved"])
    denied = len([r for r in _review_history if r.get("decision") == "denied"])

    return {
        "pending_count": len(pending),
        "approved_count": approved,
        "denied_count": denied,
        "total_reviewed": approved + denied,
        "urgent_pending": len([r for r in pending if r.get("priority") == "urgent"]),
    }
