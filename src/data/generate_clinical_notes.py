"""Generate realistic clinical notes from structured Synthea data.

Since Synthea CSV doesn't include free-text clinical notes, this script
uses an LLM to generate realistic clinical notes from structured data,
creating the UNSTRUCTURED data component needed for RAG.

Usage:
    python -m src.data.generate_clinical_notes --limit 50
"""

import argparse
import json
from datetime import datetime, UTC

from langchain_core.language_models import BaseChatModel
from src.llm_provider import get_llm
from src.config import get_settings
from src.data.models import ClinicalNote, Condition, Encounter, Medication, Patient
from src.database import get_session_factory

NOTE_GENERATION_PROMPT = """You are a physician writing a clinical note. Based on the structured patient data below, write a realistic clinical note in standard medical format.

Patient Information:
- Name: {first_name} {last_name}
- Age: {age} | Gender: {gender}
- Race: {race} | Ethnicity: {ethnicity}

Encounter:
- Type: {encounter_class}
- Date: {encounter_date}
- Description: {encounter_desc}
- Reason: {reason}

Active Conditions:
{conditions}

Current Medications:
{medications}

Write a {note_type} note (2-3 paragraphs) that includes:
1. Chief complaint and history of present illness
2. Assessment of current conditions
3. Plan including any medication adjustments or follow-up

Use standard medical abbreviations and terminology. Be specific and clinically realistic.
Do NOT include any headers or labels — write it as continuous prose as a real physician would."""


def generate_note_for_encounter(
    llm: BaseChatModel,
    patient: Patient,
    encounter: Encounter,
    conditions: list[Condition],
    medications: list[Medication],
) -> str:
    """Generate a clinical note for a specific encounter.

    Args:
        llm: Language model for generation.
        patient: Patient record.
        encounter: The encounter this note is for.
        conditions: Patient's active conditions.
        medications: Patient's current medications.

    Returns:
        Generated clinical note text.
    """
    # Calculate age at encounter
    birth_year = patient.birth_date.year if patient.birth_date else 1970
    encounter_year = encounter.start_date.year if encounter.start_date else 2024
    age = encounter_year - birth_year

    # Format conditions
    cond_text = "\n".join(
        [f"- {c.description} (Code: {c.code}, Onset: {c.start_date})" for c in conditions[:5]]
    )
    if not cond_text:
        cond_text = "- No documented conditions"

    # Format medications
    med_text = "\n".join(
        [f"- {m.description} (Code: {m.code})" for m in medications[:5]]
    )
    if not med_text:
        med_text = "- No current medications"

    # Determine note type based on encounter class
    note_type_map = {
        "ambulatory": "progress",
        "outpatient": "progress",
        "inpatient": "discharge",
        "emergency": "emergency department",
        "wellness": "wellness visit",
        "urgentcare": "urgent care",
    }
    note_type = note_type_map.get(
        encounter.encounter_class.lower() if encounter.encounter_class else "ambulatory",
        "progress",
    )

    prompt = NOTE_GENERATION_PROMPT.format(
        first_name=patient.first_name,
        last_name=patient.last_name,
        age=age,
        gender="Male" if patient.gender == "M" else "Female",
        race=patient.race or "Unknown",
        ethnicity=patient.ethnicity or "Unknown",
        encounter_class=encounter.encounter_class or "Outpatient",
        encounter_date=str(encounter.start_date)[:10] if encounter.start_date else "Unknown",
        encounter_desc=encounter.description or "General visit",
        reason=encounter.reason_description or "Routine follow-up",
        conditions=cond_text,
        medications=med_text,
        note_type=note_type,
    )

    response = llm.invoke(prompt)
    # Handle both OpenAI (str) and Gemini (list[dict]) content formats
    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return content, note_type


def main():
    parser = argparse.ArgumentParser(description="Generate clinical notes from structured data")
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of notes to generate",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model (default: from settings)",
    )

    args = parser.parse_args()

    print("🏥 Generating clinical notes from structured Synthea data...")

    llm = get_llm(temperature=0.7)

    SessionFactory = get_session_factory()
    session = SessionFactory()

    try:
        # Get patients with encounters
        patients = session.query(Patient).limit(args.limit).all()
        note_count = 0

        for patient in patients:
            # Get one encounter per patient (latest)
            encounter = (
                session.query(Encounter)
                .filter(Encounter.patient_synthea_id == patient.synthea_id)
                .order_by(Encounter.start_date.desc())
                .first()
            )

            if not encounter:
                continue

            # Get patient's conditions and medications
            conditions = (
                session.query(Condition)
                .filter(Condition.patient_synthea_id == patient.synthea_id)
                .all()
            )
            medications = (
                session.query(Medication)
                .filter(Medication.patient_synthea_id == patient.synthea_id)
                .all()
            )

            try:
                note_text, note_type = generate_note_for_encounter(
                    llm, patient, encounter, conditions, medications
                )

                clinical_note = ClinicalNote(
                    patient_synthea_id=patient.synthea_id,
                    encounter_synthea_id=encounter.synthea_id,
                    note_type=note_type,
                    content=note_text,
                    created_at=datetime.now(UTC),
                )
                session.add(clinical_note)
                session.commit()

                note_count += 1
                print(f"  ✅ [{note_count}/{args.limit}] Note for {patient.first_name} {patient.last_name} ({note_type})")

            except Exception as e:
                print(f"  ⚠️  Failed for {patient.first_name} {patient.last_name}: {e}")
                session.rollback()
                continue

        print(f"\n✅ Generated {note_count} clinical notes")

    finally:
        session.close()


if __name__ == "__main__":
    main()
