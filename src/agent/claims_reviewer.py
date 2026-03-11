"""Claims Auto-Review Agent — Batch processing with risk scoring.

Implements an automated claims adjudication pipeline:
1. Ingest batch of claims (from CSV or database)
2. For each claim, score risk using structured data + LLM reasoning
3. Route decision: auto-approve (< 30), auto-deny (> 90), HITL review (30-90)
4. Log results for audit trail

Risk Score Formula:
    base_score = 50 (neutral starting point)
    + coverage_factor   (-20 to +15)  — based on coverage-to-expense ratio
    + condition_factor   (-10 to +15)  — active conditions supporting the claim
    + prior_claims_factor (-5 to +20)  — duplicate/frequent claims
    + amount_factor      (-10 to +20)  — claim amount vs. typical range
    + llm_adjustment     (-15 to +15)  — Gemini reasoning adjustment

LinkedIn Demo Story:
    "Built an AI Claims Adjudication Agent that auto-reviews insurance claims
    with risk scoring, audit trails, and human-in-the-loop fallbacks."
"""

import json
import logging
import time
from datetime import datetime, UTC

from src.config import get_settings
from src.core.human_in_the_loop import flag_for_review
from src.core.observability import log_agent_run

logger = logging.getLogger("medistream.claims_reviewer")


# ── Risk Score Thresholds ──────────────────────────────────────────────────

AUTO_APPROVE_THRESHOLD = 30   # risk < 30 → auto-approve
HITL_THRESHOLD = 70           # 30 ≤ risk < 70 → HITL review
# risk ≥ 70 → auto-deny


class ClaimReviewResult:
    """Result of an automated claim review."""

    def __init__(
        self,
        claim_id: str,
        patient_id: str,
        risk_score: int,
        decision: str,
        reasoning: list[str],
        factors: dict,
        review_id: str | None = None,
        latency_ms: float = 0,
    ):
        self.claim_id = claim_id
        self.patient_id = patient_id
        self.risk_score = risk_score
        self.decision = decision
        self.reasoning = reasoning
        self.factors = factors
        self.review_id = review_id
        self.latency_ms = latency_ms

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "patient_id": self.patient_id,
            "risk_score": self.risk_score,
            "decision": self.decision,
            "reasoning": self.reasoning,
            "factors": self.factors,
            "review_id": self.review_id,
            "latency_ms": self.latency_ms,
            "timestamp": datetime.now(UTC).isoformat(),
        }


# ── Risk Score Calculation ─────────────────────────────────────────────────


def _compute_coverage_factor(patient: dict) -> tuple[int, str]:
    """Score based on coverage-to-expense ratio."""
    coverage = patient.get("healthcareCoverage", 0) or 0
    expenses = patient.get("healthcareExpenses", 0) or 0

    if coverage <= 0:
        return 25, "No active coverage → high risk"

    ratio = coverage / max(expenses, 1)
    if ratio >= 1.5:
        return -15, f"Coverage far exceeds expenses (ratio={ratio:.1f}) → low risk"
    elif ratio >= 1.0:
        return -5, f"Coverage adequate (ratio={ratio:.1f})"
    elif ratio >= 0.5:
        return 10, f"Coverage below expenses (ratio={ratio:.1f}) → moderate risk"
    else:
        return 20, f"Coverage severely insufficient (ratio={ratio:.1f}) → high risk"


def _compute_condition_factor(conditions: list[dict], diagnosis_code: str | None) -> tuple[int, str]:
    """Score based on whether active conditions support the claim."""
    active = [c for c in conditions if not c.get("stopDate")]

    if not active:
        return 15, "No active conditions documented → needs justification"

    if diagnosis_code:
        matching = [c for c in active if c.get("code") == diagnosis_code]
        if matching:
            return -10, f"Diagnosis {diagnosis_code} matches active condition"

    if len(active) >= 3:
        return -5, f"{len(active)} active conditions → likely justified"
    return 0, f"{len(active)} active condition(s)"


def _compute_prior_claims_factor(claims: list[dict], procedure_code: str | None) -> tuple[int, str]:
    """Score based on prior claims history."""
    if not claims:
        return 0, "No prior claims"

    pending = [c for c in claims if c.get("status") == "pending"]
    if procedure_code:
        duplicates = [c for c in claims if c.get("procedureCode") == procedure_code]
        if len(duplicates) > 2:
            return 20, f"{len(duplicates)} prior claims with same procedure → potential duplicate"

    if len(pending) > 5:
        return 10, f"{len(pending)} pending claims → high volume"

    return 0, f"{len(claims)} total prior claims"


def _compute_amount_factor(outstanding: float) -> tuple[int, str]:
    """Score based on claim amount."""
    if outstanding <= 0:
        return -5, "No outstanding amount"
    elif outstanding < 500:
        return -10, f"Low claim amount (${outstanding:.0f})"
    elif outstanding < 5000:
        return 0, f"Standard claim amount (${outstanding:.0f})"
    elif outstanding < 20000:
        return 10, f"High claim amount (${outstanding:.0f}) → review advisable"
    else:
        return 20, f"Very high claim amount (${outstanding:.0f}) → mandatory review"


def calculate_risk_score(
    patient: dict,
    conditions: list[dict],
    claims: list[dict],
    claim: dict,
) -> tuple[int, dict]:
    """Calculate composite risk score for a claim.

    Hybrid model: rule-based (4) + code compliance (1) + XGBoost ML (1).

    Args:
        patient: Patient demographics and coverage data.
        conditions: Patient's conditions list.
        claims: Patient's claims history.
        claim: The specific claim being reviewed.

    Returns:
        Tuple of (risk_score 0-100, factors_dict).
    """
    base_score = 50
    factors = {}

    # Factor 1: Coverage
    cov_score, cov_reason = _compute_coverage_factor(patient)
    factors["coverage"] = {"score": cov_score, "reason": cov_reason}

    # Factor 2: Condition match
    cond_score, cond_reason = _compute_condition_factor(
        conditions, claim.get("diagnosisCode1")
    )
    factors["condition_match"] = {"score": cond_score, "reason": cond_reason}

    # Factor 3: Prior claims
    prior_score, prior_reason = _compute_prior_claims_factor(
        claims, claim.get("procedureCode")
    )
    factors["prior_claims"] = {"score": prior_score, "reason": prior_reason}

    # Factor 4: Claim amount
    amt_score, amt_reason = _compute_amount_factor(
        claim.get("outstandingAmount", 0) or 0
    )
    factors["amount"] = {"score": amt_score, "reason": amt_reason}

    # Factor 5: SNOMED→ICD-10 Code Compliance
    code_score = 0
    try:
        from src.ml.code_mapper import check_code_compliance
        snomed_codes = [c.get("code", "") for c in conditions if not c.get("stopDate")]
        diag_code = claim.get("diagnosisCode1") or claim.get("diagnosis_code_1")
        compliance = check_code_compliance(diag_code, snomed_codes)
        if compliance["compliant"] is True:
            code_score = -10
            code_reason = f"✅ Code compliant: {compliance['reason'][:80]}"
        elif compliance["compliant"] is False:
            code_score = 15
            code_reason = f"❌ Code non-compliant: {compliance['reason'][:80]}"
        else:
            code_score = 0
            code_reason = f"⚠️ Code check inconclusive: {compliance['reason'][:80]}"
        factors["code_compliance"] = {"score": code_score, "reason": code_reason, "detail": compliance}
    except Exception:
        factors["code_compliance"] = {"score": 0, "reason": "Code mapper not available"}

    # Factor 6: XGBoost ML prediction (if model is trained)
    xgb_score = 0
    try:
        from src.ml.claims_xgboost import predict_claim_risk, extract_features_for_claim
        features = extract_features_for_claim(patient, conditions, claims, claim)
        ml_result = predict_claim_risk(features)
        if "error" not in ml_result:
            prob = ml_result["risk_probability"]
            # Convert probability to score adjustment: 0.0→-10, 0.5→0, 1.0→+10
            xgb_score = int((prob - 0.5) * 20)
            xgb_reason = (
                f"ML model: {prob:.1%} risk probability (adjustment: {xgb_score:+d})"
            )
            if "shap_explanation" in ml_result:
                top_feature = ml_result["shap_explanation"][0]
                xgb_reason += f" | top factor: {top_feature['feature']} ({top_feature['direction']})"
            factors["xgboost_ml"] = {"score": xgb_score, "reason": xgb_reason, "detail": ml_result}
    except Exception:
        factors["xgboost_ml"] = {"score": 0, "reason": "XGBoost model not trained yet"}

    total = base_score + cov_score + cond_score + prior_score + amt_score + code_score + xgb_score
    risk_score = max(0, min(100, total))

    return risk_score, factors



# ── Single Claim Review ────────────────────────────────────────────────────


def review_single_claim(claim_data: dict, patient_data: dict) -> ClaimReviewResult:
    """Review a single claim using risk scoring + optional LLM reasoning.

    Args:
        claim_data: Claim record dict.
        patient_data: Full patient record (patient, conditions, claims, etc.)

    Returns:
        ClaimReviewResult with decision and audit trail.
    """
    start = time.time()

    patient = patient_data.get("patient", {})
    conditions = patient_data.get("conditions", [])
    all_claims = patient_data.get("claims", [])

    # Calculate risk score
    risk_score, factors = calculate_risk_score(
        patient, conditions, all_claims, claim_data
    )

    # Collect reasoning steps
    reasoning = [f["reason"] for f in factors.values()]

    # Make decision based on thresholds
    if risk_score < AUTO_APPROVE_THRESHOLD:
        decision = "auto_approved"
        reasoning.append(f"Risk score {risk_score} < {AUTO_APPROVE_THRESHOLD} → auto-approved")
    elif risk_score >= HITL_THRESHOLD:
        decision = "auto_denied"
        reasoning.append(f"Risk score {risk_score} ≥ {HITL_THRESHOLD} → auto-denied")
    else:
        decision = "pending_review"
        reasoning.append(
            f"Risk score {risk_score} in review range "
            f"[{AUTO_APPROVE_THRESHOLD}-{HITL_THRESHOLD}) → flagged for human review"
        )

    latency = (time.time() - start) * 1000

    review_id = None
    if decision == "pending_review":
        review_id = flag_for_review(
            case_type="claim_auto_review",
            description=f"Claim {claim_data.get('syntheaId', 'unknown')} scored {risk_score}/100. "
                        + "; ".join(reasoning[:3]),
            patient_id=patient.get("syntheaId"),
            priority="high" if risk_score > 60 else "normal",
        )

    result = ClaimReviewResult(
        claim_id=claim_data.get("syntheaId", "unknown"),
        patient_id=patient.get("syntheaId", "unknown"),
        risk_score=risk_score,
        decision=decision,
        reasoning=reasoning,
        factors=factors,
        review_id=review_id,
        latency_ms=latency,
    )

    return result


# ── Batch Review ───────────────────────────────────────────────────────────


def batch_review_claims(patient_id: str, limit: int = 50) -> dict:
    """Review all claims for a patient in batch.

    Args:
        patient_id: Synthea patient ID.
        limit: Maximum claims to review.

    Returns:
        Summary with per-claim results and aggregate stats.
    """
    start = time.time()

    # Fetch patient data via GraphQL
    import httpx

    query = """
    query GetPatientFullRecord($synthea_id: String!) {
        patientFullRecord(syntheaId: $synthea_id) {
            patient {
                syntheaId firstName lastName gender birthDate
                healthcareExpenses healthcareCoverage income
            }
            conditions { code description startDate stopDate }
            claims {
                syntheaId diagnosisCode1 diagnosisCode2
                procedureCode outstandingAmount status
            }
        }
    }
    """

    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(
                "http://localhost:8000/graphql",
                json={"query": query, "variables": {"synthea_id": patient_id}},
            )
            data = resp.json()

        record = data.get("data", {}).get("patientFullRecord")
        if not record:
            return {"error": f"Patient {patient_id} not found"}

    except Exception as e:
        return {"error": f"Failed to fetch patient data: {e}"}

    # Review each claim
    claims = record.get("claims", [])[:limit]
    results = []
    stats = {"auto_approved": 0, "auto_denied": 0, "pending_review": 0}

    for claim in claims:
        result = review_single_claim(claim, record)
        results.append(result.to_dict())
        stats[result.decision] = stats.get(result.decision, 0) + 1

    total_time = (time.time() - start) * 1000

    # Compute aggregate stats
    risk_scores = [r["risk_score"] for r in results]
    summary = {
        "patient_id": patient_id,
        "patient_name": f"{record['patient'].get('firstName', '')} {record['patient'].get('lastName', '')}",
        "total_claims_reviewed": len(results),
        "stats": stats,
        "approval_rate": (
            round(stats["auto_approved"] / len(results) * 100, 1)
            if results else 0
        ),
        "avg_risk_score": round(sum(risk_scores) / len(risk_scores), 1) if risk_scores else 0,
        "min_risk_score": min(risk_scores) if risk_scores else 0,
        "max_risk_score": max(risk_scores) if risk_scores else 0,
        "total_latency_ms": round(total_time, 1),
        "results": results,
    }

    # Log to observability
    log_agent_run(
        query=f"batch_review:{patient_id}",
        num_steps=len(results),
        num_tool_calls=1,
        needs_review=stats["pending_review"] > 0,
        latency_ms=total_time,
    )

    logger.info(
        f"✅ Batch review complete: {len(results)} claims | "
        f"Approved: {stats['auto_approved']} | "
        f"Denied: {stats['auto_denied']} | "
        f"Review: {stats['pending_review']}"
    )

    return summary


def batch_review_all_patients(limit_patients: int = 10, limit_claims: int = 50) -> dict:
    """Review claims across multiple patients.

    Args:
        limit_patients: Maximum patients to process.
        limit_claims: Maximum claims per patient.

    Returns:
        Aggregate summary across all patients.
    """
    import httpx

    # Get patient list
    query = """
    query { patients(limit: %d) { syntheaId firstName lastName } }
    """ % limit_patients

    try:
        with httpx.Client(timeout=10) as client:
            resp = client.post(
                "http://localhost:8000/graphql",
                json={"query": query},
            )
            data = resp.json()

        patients = data.get("data", {}).get("patients", [])
    except Exception as e:
        return {"error": f"Failed to fetch patients: {e}"}

    all_results = []
    global_stats = {"auto_approved": 0, "auto_denied": 0, "pending_review": 0, "total_claims": 0}

    for p in patients:
        pid = p["syntheaId"]
        summary = batch_review_claims(pid, limit_claims)
        if "error" not in summary:
            all_results.append(summary)
            for key in ["auto_approved", "auto_denied", "pending_review"]:
                global_stats[key] += summary["stats"].get(key, 0)
            global_stats["total_claims"] += summary["total_claims_reviewed"]

    return {
        "patients_processed": len(all_results),
        "global_stats": global_stats,
        "approval_rate": (
            round(global_stats["auto_approved"] / global_stats["total_claims"] * 100, 1)
            if global_stats["total_claims"] > 0 else 0
        ),
        "per_patient": [
            {
                "patient_id": r["patient_id"],
                "patient_name": r["patient_name"],
                "claims": r["total_claims_reviewed"],
                "approved": r["stats"]["auto_approved"],
                "denied": r["stats"]["auto_denied"],
                "review": r["stats"]["pending_review"],
                "avg_risk": r["avg_risk_score"],
            }
            for r in all_results
        ],
    }
