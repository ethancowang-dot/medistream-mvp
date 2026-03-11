"""CSV Claims Batch Processor — Upload, Analyze, Score.

Processes uploaded CSV files containing insurance claims through the
6-factor hybrid risk model. Also provides a "generate sample" utility
for demo purposes using existing Synthea data.

Usage:
    # Generate sample CSV from DB
    PYTHONPATH=. .venv/bin/python -m src.agent.csv_claims_processor --generate

    # Process is typically invoked via API endpoint or Streamlit UI
"""

import csv
import re
import io
import logging
import time
from datetime import datetime, UTC

import pandas as pd

from src.agent.claims_reviewer import (
    AUTO_APPROVE_THRESHOLD,
    HITL_THRESHOLD,
    calculate_risk_score,
    ClaimReviewResult,
)
from src.core.human_in_the_loop import flag_for_review

logger = logging.getLogger("medistream.csv_processor")


# ── Sample CSV Generation ──────────────────────────────────────────────────


def generate_sample_csv(n: int = 150, output_path: str = "data/sample_claims_batch.csv") -> str:
    """Export n random claims from Synthea DB as a demo CSV.

    Returns:
        Path to the generated CSV file.
    """
    from src.data.models import Claim, Patient
    from src.database import get_session_factory

    SessionFactory = get_session_factory()
    session = SessionFactory()

    try:
        from sqlalchemy import func
        claims = (
            session.query(Claim)
            .order_by(func.random())
            .limit(n)
            .all()
        )

        rows = []
        for c in claims:
            patient = session.query(Patient).filter(
                Patient.synthea_id == c.patient_synthea_id
            ).first()

            rows.append({
                "claim_id": c.synthea_id,
                "patient_id": c.patient_synthea_id,
                "patient_name": (
                    f"{re.sub(r'[0-9]+', '', patient.first_name).strip()} "
                    f"{re.sub(r'[0-9]+', '', patient.last_name).strip()}"
                ) if patient else "Unknown",
                "diagnosis_code": c.diagnosis_code_1 or "",
                "procedure_code": c.procedure_code or "",
                "claim_amount": round(float(c.outstanding_amount or 0), 2),
                "status": "pending",
            })

        df = pd.DataFrame(rows)

        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)

        print(f"✅ Generated {len(rows)} sample claims → {output_path}")
        return output_path

    finally:
        session.close()


# ── CSV Overview ───────────────────────────────────────────────────────────


def parse_csv_overview(df: pd.DataFrame) -> dict:
    """Compute summary statistics for uploaded claims CSV.

    Returns dict with total, unique_patients, avg_amount, top_diagnoses, etc.
    """
    total = len(df)
    unique_patients = df["patient_id"].nunique() if "patient_id" in df.columns else 0
    avg_amount = round(df["claim_amount"].mean(), 2) if "claim_amount" in df.columns else 0
    max_amount = round(df["claim_amount"].max(), 2) if "claim_amount" in df.columns else 0
    total_amount = round(df["claim_amount"].sum(), 2) if "claim_amount" in df.columns else 0

    # Top diagnosis codes
    top_diagnoses = []
    if "diagnosis_code" in df.columns:
        counts = df["diagnosis_code"].value_counts().head(5)
        top_diagnoses = [{"code": k, "count": int(v)} for k, v in counts.items()]

    return {
        "total_claims": total,
        "unique_patients": unique_patients,
        "avg_claim_amount": avg_amount,
        "max_claim_amount": max_amount,
        "total_claim_amount": total_amount,
        "top_diagnoses": top_diagnoses,
        "columns": list(df.columns),
    }


# ── Batch Processing ──────────────────────────────────────────────────────


def _fetch_patient_context(patient_id: str, session) -> dict | None:
    """Fetch patient + conditions + claims from DB for enrichment."""
    from src.data.models import Claim, Condition, Patient

    patient = session.query(Patient).filter(
        Patient.synthea_id == patient_id
    ).first()

    if not patient:
        return None

    conditions = session.query(Condition).filter(
        Condition.patient_synthea_id == patient_id
    ).all()

    claims = session.query(Claim).filter(
        Claim.patient_synthea_id == patient_id
    ).all()

    return {
        "patient": {
            "syntheaId": patient.synthea_id,
            "firstName": patient.first_name,
            "lastName": patient.last_name,
            "healthcareCoverage": patient.healthcare_coverage or 0,
            "healthcareExpenses": patient.healthcare_expenses or 0,
            "income": patient.income or 0,
            "birthDate": str(patient.birth_date) if patient.birth_date else None,
        },
        "conditions": [
            {"code": c.code, "description": c.description, "stopDate": str(c.stop_date) if c.stop_date else None}
            for c in conditions
        ],
        "claims": [
            {
                "syntheaId": c.synthea_id,
                "diagnosisCode1": c.diagnosis_code_1,
                "procedureCode": c.procedure_code,
                "outstandingAmount": c.outstanding_amount or 0,
                "status": c.status,
            }
            for c in claims
        ],
    }


def process_csv_batch(
    df: pd.DataFrame,
    progress_callback=None,
) -> dict:
    """Process all claims in a CSV through the 6-factor risk model.

    Args:
        df: DataFrame with columns: claim_id, patient_id, diagnosis_code,
            procedure_code, claim_amount, status.
        progress_callback: Optional callable(current, total, result_dict)
            for real-time progress updates.

    Returns:
        Dict with results list and aggregate stats.
    """
    from src.database import get_session_factory

    SessionFactory = get_session_factory()
    session = SessionFactory()

    start = time.time()
    results = []
    stats = {"auto_approved": 0, "auto_denied": 0, "pending_review": 0}
    patient_cache = {}

    try:
        total = len(df)

        for idx, row in df.iterrows():
            claim_start = time.time()
            patient_id = str(row.get("patient_id", ""))

            # Fetch & cache patient context
            if patient_id not in patient_cache:
                ctx = _fetch_patient_context(patient_id, session)
                patient_cache[patient_id] = ctx

            ctx = patient_cache.get(patient_id)

            # Build claim dict
            claim_dict = {
                "syntheaId": str(row.get("claim_id", f"csv-{idx}")),
                "diagnosisCode1": str(row.get("diagnosis_code", "")),
                "procedureCode": str(row.get("procedure_code", "")),
                "outstandingAmount": float(row.get("claim_amount", 0)),
                "status": str(row.get("status", "pending")),
            }

            if ctx:
                # Full 6-factor scoring
                patient = ctx["patient"]
                conditions = ctx["conditions"]
                all_claims = ctx["claims"]

                risk_score, factors = calculate_risk_score(
                    patient, conditions, all_claims, claim_dict
                )
            else:
                # Standalone scoring (limited factors)
                risk_score = 50
                factors = {"note": {"score": 0, "reason": "Patient not found in DB — limited scoring"}}

                # Amount factor only
                amount = float(row.get("claim_amount", 0))
                if amount > 20000:
                    risk_score += 20
                    factors["amount"] = {"score": 20, "reason": f"Very high amount (${amount:,.0f})"}
                elif amount > 5000:
                    risk_score += 10
                    factors["amount"] = {"score": 10, "reason": f"High amount (${amount:,.0f})"}

            # Decision
            if risk_score < AUTO_APPROVE_THRESHOLD:
                decision = "auto_approved"
            elif risk_score >= HITL_THRESHOLD:
                decision = "auto_denied"
            else:
                decision = "pending_review"

            stats[decision] += 1
            latency = (time.time() - claim_start) * 1000

            result = {
                "row_index": int(idx),
                "claim_id": claim_dict["syntheaId"],
                "patient_id": patient_id,
                "patient_name": row.get("patient_name", ctx["patient"]["firstName"] + " " + ctx["patient"]["lastName"] if ctx else "Unknown"),
                "diagnosis_code": claim_dict["diagnosisCode1"],
                "claim_amount": claim_dict["outstandingAmount"],
                "risk_score": risk_score,
                "decision": decision,
                "factors": factors,
                "reasoning": [f["reason"] for f in factors.values() if isinstance(f, dict) and "reason" in f],
                "latency_ms": round(latency, 1),
            }

            results.append(result)

            if progress_callback:
                progress_callback(idx + 1, total, result)

        total_time = (time.time() - start) * 1000

        # HITL flagging for pending_review claims
        hitl_count = 0
        for r in results:
            if r["decision"] == "pending_review":
                flag_for_review(
                    case_type="csv_batch_review",
                    description=(
                        f"Claim {r['claim_id']} scored {r['risk_score']}/100. "
                        + "; ".join(r["reasoning"][:3])
                    ),
                    patient_id=r["patient_id"],
                    priority="high" if r["risk_score"] > 60 else "normal",
                )
                hitl_count += 1

        risk_scores = [r["risk_score"] for r in results]

        return {
            "total_processed": len(results),
            "stats": stats,
            "approval_rate": round(stats["auto_approved"] / max(len(results), 1) * 100, 1),
            "denial_rate": round(stats["auto_denied"] / max(len(results), 1) * 100, 1),
            "hitl_rate": round(stats["pending_review"] / max(len(results), 1) * 100, 1),
            "avg_risk_score": round(sum(risk_scores) / max(len(risk_scores), 1), 1),
            "max_risk_score": max(risk_scores) if risk_scores else 0,
            "min_risk_score": min(risk_scores) if risk_scores else 0,
            "total_latency_ms": round(total_time, 1),
            "hitl_flagged": hitl_count,
            "results": results,
        }

    finally:
        session.close()


# ── Agent Chat about Batch Results ─────────────────────────────────────────


def answer_batch_question(question: str, batch_results: dict) -> str:
    """Answer admin questions about batch processing results.

    Uses the configured LLM (Gemini/OpenAI) to generate intelligent,
    context-aware answers. Falls back to rule-based responses if LLM
    is unavailable.
    """
    results = batch_results.get("results", [])
    stats = batch_results.get("stats", {})

    # ── Try LLM-powered response first ──
    try:
        answer = _llm_answer(question, batch_results)
        if answer:
            return answer
    except Exception as e:
        logger.warning(f"LLM answer failed, falling back to rules: {e}")

    # ── Fallback: rule-based ──
    return _rule_based_answer(question, batch_results)


def _llm_answer(question: str, batch_results: dict) -> str | None:
    """Use LLM to answer questions about batch results."""
    from src.llm_provider import get_llm

    results = batch_results.get("results", [])
    stats = batch_results.get("stats", {})

    # Build context: aggregate stats + top claims sample
    denied = [r for r in results if r["decision"] == "auto_denied"]
    approved = [r for r in results if r["decision"] == "auto_approved"]
    pending = [r for r in results if r["decision"] == "pending_review"]

    # Sample claims for context (limit to avoid token overflow)
    top_risk = sorted(results, key=lambda x: x["risk_score"], reverse=True)[:10]
    sample_claims = "\n".join(
        f"  - {r['claim_id'][:16]} | Patient: {r.get('patient_name', 'N/A')} | "
        f"Dx: {r.get('diagnosis_code', '')} | Amount: ${r.get('claim_amount', 0):,.0f} | "
        f"Risk: {r['risk_score']}/100 | Decision: {r['decision']} | "
        f"Reasons: {'; '.join(r.get('reasoning', [])[:2])}"
        for r in top_risk
    )

    denied_sample = "\n".join(
        f"  - {r['claim_id'][:16]} | {r.get('patient_name', 'N/A')} | "
        f"Risk: {r['risk_score']} | {'; '.join(r.get('reasoning', [])[:2])}"
        for r in denied[:8]
    )

    approved_sample = "\n".join(
        f"  - {r['claim_id'][:16]} | {r.get('patient_name', 'N/A')} | "
        f"Risk: {r['risk_score']}"
        for r in approved[:5]
    )

    system_prompt = f"""You are MediStream Agent, an AI claims adjudication assistant.
You have just completed a batch review of {batch_results.get('total_processed', 0)} insurance claims.

## Batch Statistics
- Total processed: {batch_results.get('total_processed', 0)}
- Auto-approved: {stats.get('auto_approved', 0)} ({batch_results.get('approval_rate', 0)}%)
- Auto-denied: {stats.get('auto_denied', 0)} ({batch_results.get('denial_rate', 0)}%)
- Pending human review: {stats.get('pending_review', 0)} ({batch_results.get('hitl_rate', 0)}%)
- Average risk score: {batch_results.get('avg_risk_score', 0)}/100
- Processing time: {batch_results.get('total_latency_ms', 0)/1000:.1f}s

## Top 10 Highest-Risk Claims
{sample_claims}

## Denied Claims (sample, {len(denied)} total)
{denied_sample}

## Approved Claims (sample, {len(approved)} total)
{approved_sample}

## Instructions
- Answer the user's question using the data above.
- Respond in the SAME LANGUAGE the user asks in (English, Chinese, Japanese, Korean, etc.).
- Use markdown formatting: **bold** for emphasis, bullet points for lists.
- Be concise but thorough. Include specific claim IDs and data when relevant.
- If asked about a specific claim, search the data above.
- If asked to do something outside your capabilities, explain what you can do instead.
"""

    llm = get_llm(temperature=0.2)
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ])

    # Extract text content
    content = response.content
    if isinstance(content, list):
        content = content[0].get("text", "") if content else ""

    return content.strip() if content else None


def _rule_based_answer(question: str, batch_results: dict) -> str:
    """Fallback rule-based answers when LLM is unavailable."""
    results = batch_results.get("results", [])
    stats = batch_results.get("stats", {})
    q = question.lower()

    if any(k in q for k in ["拒", "denied", "deny", "reject"]):
        denied = [r for r in results if r["decision"] == "auto_denied"]
        if not denied:
            return "✅ No claims were auto-denied in this batch."
        lines = [f"{len(denied)} claims were auto-denied:\n"]
        for r in denied[:10]:
            reasons = "; ".join(r["reasoning"][:2])
            lines.append(f"- **{r['claim_id'][:12]}** ({r['patient_name']}) — Risk: {r['risk_score']}/100 — {reasons}")
        if len(denied) > 10:
            lines.append(f"\n... and {len(denied) - 10} more")
        return "\n".join(lines)

    if any(k in q for k in ["approve", "通過", "核准"]):
        approved = [r for r in results if r["decision"] == "auto_approved"]
        avg = sum(r["risk_score"] for r in approved) / max(len(approved), 1)
        return f"✅ {len(approved)} claims auto-approved ({batch_results.get('approval_rate', 0)}%).\nAverage risk score: {avg:.0f}/100."

    if any(k in q for k in ["最高", "high", "top", "worst", "risk"]):
        sorted_r = sorted(results, key=lambda x: x["risk_score"], reverse=True)[:5]
        lines = ["🔴 Top 5 highest-risk claims:\n"]
        for r in sorted_r:
            reasons = "; ".join(r["reasoning"][:2])
            lines.append(f"- **{r['claim_id'][:12]}** — Score: {r['risk_score']}/100 — {reasons}")
        return "\n".join(lines)

    if any(k in q for k in ["pending", "review", "人工", "hitl"]):
        pending = [r for r in results if r["decision"] == "pending_review"]
        return f"🟡 {len(pending)} claims need human review ({batch_results.get('hitl_rate', 0)}%).\nAll added to HITL queue."

    if any(k in q for k in ["summary", "摘要", "overview"]):
        return (
            f"📊 **Batch Review Summary**\n\n"
            f"- Total: **{batch_results['total_processed']}**\n"
            f"- ✅ Approved: **{stats.get('auto_approved', 0)}** ({batch_results.get('approval_rate', 0)}%)\n"
            f"- ❌ Denied: **{stats.get('auto_denied', 0)}** ({batch_results.get('denial_rate', 0)}%)\n"
            f"- 🟡 HITL: **{stats.get('pending_review', 0)}** ({batch_results.get('hitl_rate', 0)}%)\n"
            f"- Avg risk: **{batch_results.get('avg_risk_score', 0)}**/100"
        )

    return (
        f"Processed **{batch_results['total_processed']}** claims. "
        f"Approved {batch_results.get('approval_rate', 0)}%, "
        f"denied {batch_results.get('denial_rate', 0)}%, "
        f"HITL {batch_results.get('hitl_rate', 0)}%.\n\n"
        f"Try: 'Which were denied?', 'Top risks?', 'Summary'"
    )

# ── CLI ────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CSV Claims Batch Processor")
    parser.add_argument("--generate", action="store_true", help="Generate sample CSV from DB")
    parser.add_argument("--n", type=int, default=150, help="Number of claims to generate")
    parser.add_argument("--process", type=str, help="Process a CSV file")
    args = parser.parse_args()

    if args.generate:
        generate_sample_csv(n=args.n)
    elif args.process:
        df = pd.read_csv(args.process)
        print(f"\n📊 Overview: {parse_csv_overview(df)}")
        result = process_csv_batch(df)
        print(f"\n✅ Processed {result['total_processed']} claims")
        print(f"   Approved: {result['stats']['auto_approved']}")
        print(f"   Denied: {result['stats']['auto_denied']}")
        print(f"   HITL: {result['stats']['pending_review']}")
