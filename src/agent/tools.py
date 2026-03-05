"""Agent tools — Function calling implementations.

Each tool wraps a backend capability that the LangGraph agent can invoke
through function calling. This demonstrates the JD requirement:
"Build agentic workflows using function calling, tool orchestration, and reasoning loops."
"""

import json

import httpx
from langchain_core.tools import tool

from src.config import get_settings


@tool
def query_patient_records(patient_id: str, fields: str = "all") -> str:
    """Query structured patient records from the database via GraphQL.

    Args:
        patient_id: The Synthea patient ID.
        fields: Comma-separated fields to retrieve, or 'all' for full record.
            Options: demographics, encounters, conditions, medications, claims.

    Returns:
        JSON string of patient data from the database.
    """
    settings = get_settings()

    query = """
    query GetPatientFullRecord($synthea_id: String!) {
        patientFullRecord(syntheaId: $synthea_id) {
            patient {
                syntheaId
                firstName
                lastName
                gender
                birthDate
                race
                healthcareExpenses
                healthcareCoverage
                income
            }
            encounters {
                encounterClass
                description
                startDate
                totalClaimCost
                payerCoverage
            }
            conditions {
                code
                description
                startDate
                stopDate
            }
            medications {
                code
                description
                baseCost
                totalCost
            }
            claims {
                syntheaId
                diagnosisCode1
                procedureCode
                outstandingAmount
                status
            }
        }
    }
    """

    try:
        with httpx.Client(timeout=10) as client:
            response = client.post(
                "http://localhost:8000/graphql",
                json={"query": query, "variables": {"synthea_id": patient_id}},
            )
            data = response.json()

            if "errors" in data:
                return json.dumps({"error": data["errors"][0]["message"]})

            record = data.get("data", {}).get("patientFullRecord")
            if not record:
                return json.dumps({"error": f"Patient {patient_id} not found"})

            # Filter fields if specified
            if fields != "all":
                requested = [f.strip() for f in fields.split(",")]
                filtered = {"patient": record.get("patient", {})}
                for field in requested:
                    if field in record:
                        filtered[field] = record[field]
                return json.dumps(filtered, default=str, indent=2)

            return json.dumps(record, default=str, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Failed to query patient records: {str(e)}"})


@tool
def search_medical_guidelines(query: str) -> str:
    """Search clinical notes and medical guidelines using RAG.

    Retrieves relevant clinical documentation to support decision-making.
    Results include source citations for grounding.

    Args:
        query: Natural language search query about medical conditions,
            procedures, or guidelines.

    Returns:
        JSON string with answer, sources, and confidence.
    """
    try:
        from src.rag.retriever import retrieve_with_sources

        result = retrieve_with_sources(query, k=5)
        return json.dumps(result, default=str, indent=2)

    except Exception as e:
        return json.dumps({"error": f"RAG search failed: {str(e)}"})


@tool
def check_claims_eligibility(patient_id: str, procedure_code: str) -> str:
    """Check if a patient is eligible for a specific medical procedure/claim.

    Analyzes patient's insurance coverage, medical history, and relevant
    guidelines to determine eligibility.

    Args:
        patient_id: The Synthea patient ID.
        procedure_code: SNOMED or CPT procedure code to check.

    Returns:
        JSON string with eligibility determination and reasoning.
    """
    try:
        # Get patient data
        patient_data = json.loads(
            query_patient_records.invoke({"patient_id": patient_id, "fields": "all"})
        )

        if "error" in patient_data:
            return json.dumps(patient_data)

        patient = patient_data.get("patient", {})
        conditions = patient_data.get("conditions", [])
        claims = patient_data.get("claims", [])

        # Basic eligibility rules
        coverage = patient.get("healthcareCoverage", 0)
        expenses = patient.get("healthcareExpenses", 0)
        has_active_conditions = len([c for c in conditions if not c.get("stopDate")]) > 0

        # Check for existing claims with same procedure
        existing_claims = [c for c in claims if c.get("procedureCode") == procedure_code]
        has_prior_claim = len(existing_claims) > 0

        # Determine eligibility
        if coverage <= 0:
            eligibility = "NOT ELIGIBLE"
            reason = "Patient has no active healthcare coverage."
            confidence = "HIGH"
        elif has_prior_claim:
            eligibility = "NEEDS REVIEW"
            reason = f"Patient has {len(existing_claims)} prior claim(s) with the same procedure code. Manual review required for duplicate check."
            confidence = "MEDIUM"
        elif has_active_conditions:
            eligibility = "ELIGIBLE"
            reason = "Patient has active conditions and healthcare coverage."
            confidence = "MEDIUM"
        else:
            eligibility = "NEEDS REVIEW"
            reason = "Patient has coverage but no documented active conditions. Medical necessity review needed."
            confidence = "LOW"

        result = {
            "patient_id": patient_id,
            "procedure_code": procedure_code,
            "eligibility": eligibility,
            "reason": reason,
            "confidence": confidence,
            "coverage_amount": coverage,
            "total_expenses": expenses,
            "active_conditions_count": len([c for c in conditions if not c.get("stopDate")]),
            "prior_claims_count": len(existing_claims),
        }

        return json.dumps(result, default=str, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Eligibility check failed: {str(e)}"})


@tool
def extract_medical_entities(text: str) -> str:
    """Extract medical entities from clinical text using BioBERT NER.

    Identifies diseases, medications, procedures, and lab tests
    from unstructured clinical notes.

    Args:
        text: Clinical text to analyze.

    Returns:
        JSON string with categorized medical entities.
    """
    try:
        from src.ml.ner_inference import extract_entities_summary

        result = extract_entities_summary(text)
        return json.dumps(result, default=str, indent=2)

    except Exception as e:
        return json.dumps({"error": f"NER extraction failed: {str(e)}"})


# List of all tools for the agent
AGENT_TOOLS = [
    query_patient_records,
    search_medical_guidelines,
    check_claims_eligibility,
    extract_medical_entities,
]
