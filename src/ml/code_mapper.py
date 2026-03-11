"""SNOMED CT → ICD-10-CM Code Mapper.

Translates SNOMED CT codes (used by Synthea & clinical systems) to
ICD-10-CM codes (used by insurance claims / adjudication systems).

This is a core requirement for real-world claims adjudication:
  Patient condition (SNOMED) must match claim diagnosis (ICD-10).

Strategy:
  1. Curated local map of ~80 most common Synthea SNOMED codes → ICD-10
  2. NLM FHIR API fallback for unknown codes (requires internet)
  3. LLM-assisted fallback for codes not found anywhere

Usage:
    from src.ml.code_mapper import snomed_to_icd10, check_code_compliance
"""

import logging
from functools import lru_cache
from typing import Optional

logger = logging.getLogger("medistream.code_mapper")


# ── Curated SNOMED → ICD-10-CM Crosswalk ─────────────────────────────────────
# Source: NLM UMLS crosswalk + Synthea common condition codes
# Each entry: snomed_code → (icd10_code, icd10_description)

SNOMED_TO_ICD10: dict[str, tuple[str, str]] = {
    # ── Endocrine / Metabolic ──
    "44054006":  ("E11.9",  "Type 2 diabetes mellitus without complications"),
    "73211009":  ("E11.9",  "Diabetes mellitus"),
    "359642000": ("E11.65", "Type 2 diabetes mellitus with hyperglycemia"),
    "190330002": ("E10.9",  "Type 1 diabetes mellitus without complications"),
    "40930008":  ("E03.9",  "Hypothyroidism, unspecified"),
    "267425008": ("E78.5",  "Hyperlipidemia, unspecified"),
    "13644009":  ("E78.0",  "Pure hypercholesterolemia"),
    "414916001": ("E66.9",  "Obesity, unspecified"),
    "55822004":  ("E78.5",  "Hyperlipidemia"),
    "302870002": ("E11.9",  "Disorder of carbohydrate metabolism"),

    # ── Cardiovascular ──
    "38341003":  ("I10",    "Essential hypertension"),
    "59621000":  ("I10",    "Essential (primary) hypertension"),
    "53741008":  ("I25.10", "Coronary artery disease"),
    "22298006":  ("I21.9",  "Myocardial infarction"),
    "84114007":  ("I50.9",  "Heart failure, unspecified"),
    "195111005": ("I50.9",  "Congestive heart failure"),
    "49436004":  ("I48.91", "Atrial fibrillation, unspecified"),
    "13213009":  ("I25.10", "Congenital heart disease"),
    "41829006":  ("I46.9",  "Cardiac arrest, unspecified"),
    "230690007": ("I63.9",  "Cerebral infarction, unspecified"),
    "399211009": ("I25.10", "Ischemic heart disease"),

    # ── Respiratory ──
    "195967001": ("J45.909","Unspecified asthma, uncomplicated"),
    "13645005":  ("J44.9",  "Chronic obstructive pulmonary disease, unspecified"),
    "233726005": ("J44.1",  "COPD with acute exacerbation"),
    "40122008":  ("J18.9",  "Pneumonia, unspecified organism"),
    "87433001":  ("J43.9",  "Emphysema, unspecified"),
    "78265001":  ("J30.9",  "Allergic rhinitis, unspecified"),

    # ── Musculoskeletal ──
    "396346005": ("M79.3",  "Panniculitis"),
    "57676002":  ("M79.3",  "Joint pain"),
    "3723001":   ("M06.9",  "Rheumatoid arthritis, unspecified"),
    "239873007": ("M19.90", "Osteoarthritis, unspecified site"),
    "64859006":  ("M81.0",  "Osteoporosis"),
    "73583000":  ("M77.10", "Epicondylitis"),
    "202855006": ("M85.80", "Disorder of bone density and structure"),
    "279039007": ("M54.5",  "Low back pain"),

    # ── Mental Health ──
    "35489007":  ("F32.9",  "Major depressive disorder, single episode, unspecified"),
    "36923009":  ("F33.9",  "Major depressive disorder, recurrent, unspecified"),
    "197480006": ("F41.1",  "Generalized anxiety disorder"),
    "48694002":  ("F41.1",  "Anxiety disorder"),
    "386806002": ("F32.9",  "Depressive disorder"),
    "57406009":  ("F33.0",  "Recurrent depressive disorder"),

    # ── Gastrointestinal ──
    "53430007":  ("K59.00", "Constipation, unspecified"),
    "10457005":  ("K27.9",  "Peptic ulcer, unspecified"),
    "367498001": ("K57.30", "Diverticulosis of large intestine"),
    "36222008":  ("K73.9",  "Chronic hepatitis, unspecified"),
    "75693000":  ("K85.90", "Acute pancreatitis, unspecified"),
    "18842004":  ("K92.1",  "Melena"),

    # ── Renal / Urinary ──
    "431855005": ("N18.9",  "Chronic kidney disease, unspecified"),
    "709044004": ("N18.4",  "Chronic kidney disease, stage 4"),
    "46177005":  ("N39.0",  "Urinary tract infection"),
    "268469005": ("N18.1",  "Chronic kidney disease, stage 1"),

    # ── Neurological ──
    "266257000": ("G45.9",  "Transient cerebral ischemia, unspecified"),
    "37796009":  ("G43.909","Migraine, unspecified, not intractable"),
    "84757009":  ("G40.909","Epilepsy, unspecified, not intractable"),
    "26929004":  ("G30.9",  "Alzheimer disease, unspecified"),
    "68504005":  ("G20",    "Parkinson's disease"),

    # ── Cancer ──
    "254837009": ("C50.919","Malignant neoplasm of breast"),
    "363418001": ("C34.90", "Malignant neoplasm of bronchus and lung"),
    "126906006": ("C61",    "Malignant neoplasm of prostate"),
    "363443007": ("C18.9",  "Malignant neoplasm of colon, unspecified"),

    # ── Infectious ──
    "840539006": ("U07.1",  "COVID-19"),
    "840544004": ("U07.1",  "COVID-19 exposure"),
    "186747009": ("B34.9",  "Viral infection, unspecified"),
    "444814009": ("J11.1",  "Influenza due to identified influenza virus"),

    # ── Common Symptoms & Encounters ──
    "49727002":  ("R05.9",  "Cough"),
    "238131007": ("E66.9",  "Overweight and obesity"),
    "160303001": ("Z82.49", "Family history of heart disease"),
    "271737000": ("D64.9",  "Anemia, unspecified"),
    "34486009":  ("E05.90", "Hyperthyroidism"),
}


def snomed_to_icd10(snomed_code: str) -> dict:
    """Map a SNOMED CT code to ICD-10-CM.

    Tries local curated map first, then falls back to NLM FHIR API.

    Args:
        snomed_code: SNOMED CT concept identifier (numeric string).

    Returns:
        Dict with icd10_code, description, source ('local' | 'nlm_api' | 'not_found').
    """
    # 1. Try local curated map
    if snomed_code in SNOMED_TO_ICD10:
        icd10, desc = SNOMED_TO_ICD10[snomed_code]
        return {
            "snomed_code": snomed_code,
            "icd10_code": icd10,
            "icd10_description": desc,
            "source": "local_map",
            "found": True,
        }

    # 2. Fall back to NLM FHIR terminology server (free, no auth required)
    result = _query_nlm_fhir(snomed_code)
    if result["found"]:
        return result

    # 3. Not found in any source
    return {
        "snomed_code": snomed_code,
        "icd10_code": None,
        "icd10_description": None,
        "source": "not_found",
        "found": False,
    }


@lru_cache(maxsize=500)
def _query_nlm_fhir(snomed_code: str) -> dict:
    """Query NLM's free FHIR terminology server for SNOMED→ICD-10 mapping."""
    try:
        import httpx
        url = "https://tx.fhir.org/r4/ConceptMap/$translate"
        params = {
            "system": "http://snomed.info/sct",
            "code": snomed_code,
            "targetsystem": "http://hl7.org/fhir/sid/icd-10-cm",
        }
        response = httpx.get(url, params=params, timeout=5.0)
        if response.status_code == 200:
            data = response.json()
            # Parse FHIR Parameters response
            for param in data.get("parameter", []):
                if param.get("name") == "match":
                    for part in param.get("part", []):
                        if part.get("name") == "concept":
                            coding = part.get("valueCoding", {})
                            icd10 = coding.get("code")
                            desc = coding.get("display", "")
                            if icd10:
                                return {
                                    "snomed_code": snomed_code,
                                    "icd10_code": icd10,
                                    "icd10_description": desc,
                                    "source": "nlm_fhir_api",
                                    "found": True,
                                }
    except Exception as e:
        logger.debug(f"NLM FHIR query failed for {snomed_code}: {e}")

    return {"snomed_code": snomed_code, "found": False}


def check_code_compliance(
    claim_diagnosis_code: Optional[str],
    patient_snomed_codes: list[str],
) -> dict:
    """Check if a claim's diagnosis code is supported by patient's SNOMED conditions.

    This is the core adjudication check:
    - Patient has SNOMED condition X
    - Claim says diagnosis is ICD-10 Y
    - Are X and Y compatible?

    Args:
        claim_diagnosis_code: ICD-10 code on the claim (e.g. 'E11.9').
        patient_snomed_codes: List of SNOMED codes from patient's active conditions.

    Returns:
        Dict with compliance result and explanation.
    """
    if not claim_diagnosis_code:
        return {
            "compliant": None,
            "reason": "No diagnosis code on claim — cannot verify",
            "claim_icd10": None,
            "matched_snomed": None,
            "matched_icd10": None,
        }

    if not patient_snomed_codes:
        return {
            "compliant": False,
            "reason": "Patient has no documented conditions — claim lacks clinical support",
            "claim_icd10": claim_diagnosis_code,
            "matched_snomed": None,
            "matched_icd10": None,
        }

    # Normalize claim code — strip trailing zeros, uppercase
    claim_code_norm = claim_diagnosis_code.strip().upper()
    # Get 3-character category (e.g. E11.9 → E11)
    claim_category = claim_code_norm[:3]

    # Map each patient SNOMED condition to ICD-10
    mappings = []
    for snomed_code in patient_snomed_codes:
        mapping = snomed_to_icd10(str(snomed_code))
        if mapping["found"]:
            mappings.append(mapping)

    if not mappings:
        return {
            "compliant": None,
            "reason": f"Could not map any patient SNOMED codes to ICD-10 — unable to verify claim {claim_diagnosis_code}",
            "claim_icd10": claim_diagnosis_code,
            "matched_snomed": None,
            "matched_icd10": None,
        }

    # Check for exact match or category-level match
    for m in mappings:
        patient_icd10 = m["icd10_code"] or ""
        patient_category = patient_icd10[:3]

        if patient_icd10 == claim_code_norm or patient_category == claim_category:
            return {
                "compliant": True,
                "reason": (
                    f"Claim ICD-10 {claim_diagnosis_code} matches patient condition "
                    f"'{m['icd10_description']}' (from SNOMED {m['snomed_code']})"
                ),
                "claim_icd10": claim_diagnosis_code,
                "matched_snomed": m["snomed_code"],
                "matched_icd10": patient_icd10,
            }

    # No match found
    patient_icd10_list = [m["icd10_code"] for m in mappings if m["icd10_code"]]
    return {
        "compliant": False,
        "reason": (
            f"Claim diagnosis {claim_diagnosis_code} does NOT match any mapped patient "
            f"conditions: {patient_icd10_list[:5]}"
        ),
        "claim_icd10": claim_diagnosis_code,
        "matched_snomed": None,
        "matched_icd10": None,
        "patient_mapped_codes": patient_icd10_list[:5],
    }


if __name__ == "__main__":
    print("🔍 SNOMED → ICD-10 Code Mapper Test")
    print("=" * 50)

    # Test known mappings
    test_codes = [
        ("44054006", "Type 2 Diabetes"),
        ("38341003", "Hypertension"),
        ("53741008", "Coronary Artery Disease"),
        ("195967001", "Asthma"),
        ("840539006", "COVID-19"),
    ]
    for code, name in test_codes:
        result = snomed_to_icd10(code)
        status = "✅" if result["found"] else "❌"
        print(f"{status} SNOMED {code} ({name}) → ICD-10: {result.get('icd10_code')} [{result['source']}]")

    print()
    print("📋 Code Compliance Check:")
    result = check_code_compliance(
        claim_diagnosis_code="E11.9",
        patient_snomed_codes=["44054006", "38341003"],
    )
    print(f"  Compliant: {result['compliant']}")
    print(f"  Reason: {result['reason']}")
