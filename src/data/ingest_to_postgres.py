"""Ingest Synthea CSV data into PostgreSQL.

Reads downloaded Synthea CSV files and populates the database tables.

Usage:
    python -m src.data.ingest_to_postgres --data-dir data/synthea_output
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from src.data.models import Claim, Condition, Encounter, Medication, Patient
from src.database import get_session_factory, init_db


def parse_date(date_str: str | None):
    """Parse date string from Synthea CSV."""
    if not date_str or pd.isna(date_str):
        return None
    try:
        return datetime.strptime(str(date_str)[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def parse_datetime(dt_str: str | None):
    """Parse datetime string from Synthea CSV."""
    if not dt_str or pd.isna(dt_str):
        return None
    try:
        return datetime.fromisoformat(str(dt_str).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        try:
            return datetime.strptime(str(dt_str)[:19], "%Y-%m-%dT%H:%M:%S")
        except (ValueError, TypeError):
            return parse_date(dt_str)


def safe_float(val) -> float:
    """Safely convert to float."""
    try:
        if pd.isna(val):
            return 0.0
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def safe_str(val) -> str | None:
    """Safely convert to string."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    return str(val)


def ingest_patients(session: Session, data_dir: Path) -> int:
    """Ingest patients.csv into the patients table."""
    filepath = data_dir / "patients.csv"
    if not filepath.exists():
        print("  ⚠️  patients.csv not found, skipping")
        return 0

    df = pd.read_csv(filepath)
    count = 0

    for _, row in df.iterrows():
        patient = Patient(
            synthea_id=str(row["Id"]),
            birth_date=parse_date(row.get("BIRTHDATE")),
            death_date=parse_date(row.get("DEATHDATE")),
            ssn=safe_str(row.get("SSN")),
            first_name=str(row.get("FIRST", "Unknown")),
            last_name=str(row.get("LAST", "Unknown")),
            gender=str(row.get("GENDER", "U"))[0],
            race=safe_str(row.get("RACE")),
            ethnicity=safe_str(row.get("ETHNICITY")),
            address=safe_str(row.get("ADDRESS")),
            city=safe_str(row.get("CITY")),
            state=safe_str(row.get("STATE")),
            zip_code=safe_str(row.get("ZIP")),
            county=safe_str(row.get("COUNTY")),
            healthcare_expenses=safe_float(row.get("HEALTHCARE_EXPENSES")),
            healthcare_coverage=safe_float(row.get("HEALTHCARE_COVERAGE")),
            income=safe_float(row.get("INCOME")),
        )
        session.add(patient)
        count += 1

    session.commit()
    return count


def ingest_encounters(session: Session, data_dir: Path) -> int:
    """Ingest encounters.csv into the encounters table."""
    filepath = data_dir / "encounters.csv"
    if not filepath.exists():
        print("  ⚠️  encounters.csv not found, skipping")
        return 0

    df = pd.read_csv(filepath)
    count = 0

    # Get valid patient IDs
    valid_patients = {p.synthea_id for p in session.query(Patient.synthea_id).all()}

    for _, row in df.iterrows():
        patient_id = str(row["PATIENT"])
        if patient_id not in valid_patients:
            continue

        encounter = Encounter(
            synthea_id=str(row["Id"]),
            patient_synthea_id=patient_id,
            encounter_class=str(row.get("ENCOUNTERCLASS", "unknown")),
            code=safe_str(row.get("CODE")),
            description=safe_str(row.get("DESCRIPTION")),
            start_date=parse_datetime(row.get("START")) or datetime.now(),
            stop_date=parse_datetime(row.get("STOP")),
            reason_code=safe_str(row.get("REASONCODE")),
            reason_description=safe_str(row.get("REASONDESCRIPTION")),
            base_encounter_cost=safe_float(row.get("BASE_ENCOUNTER_COST")),
            total_claim_cost=safe_float(row.get("TOTAL_CLAIM_COST")),
            payer_coverage=safe_float(row.get("PAYER_COVERAGE")),
        )
        session.add(encounter)
        count += 1

    session.commit()
    return count


def ingest_conditions(session: Session, data_dir: Path) -> int:
    """Ingest conditions.csv into the conditions table."""
    filepath = data_dir / "conditions.csv"
    if not filepath.exists():
        print("  ⚠️  conditions.csv not found, skipping")
        return 0

    df = pd.read_csv(filepath)
    count = 0

    valid_patients = {p.synthea_id for p in session.query(Patient.synthea_id).all()}

    for _, row in df.iterrows():
        patient_id = str(row["PATIENT"])
        if patient_id not in valid_patients:
            continue

        condition = Condition(
            patient_synthea_id=patient_id,
            encounter_synthea_id=safe_str(row.get("ENCOUNTER")),
            code=str(row.get("CODE", "")),
            description=str(row.get("DESCRIPTION", "")),
            start_date=parse_date(row.get("START")) or datetime.now().date(),
            stop_date=parse_date(row.get("STOP")),
        )
        session.add(condition)
        count += 1

    session.commit()
    return count


def ingest_medications(session: Session, data_dir: Path) -> int:
    """Ingest medications.csv into the medications table."""
    filepath = data_dir / "medications.csv"
    if not filepath.exists():
        print("  ⚠️  medications.csv not found, skipping")
        return 0

    df = pd.read_csv(filepath)
    count = 0

    valid_patients = {p.synthea_id for p in session.query(Patient.synthea_id).all()}

    for _, row in df.iterrows():
        patient_id = str(row["PATIENT"])
        if patient_id not in valid_patients:
            continue

        medication = Medication(
            patient_synthea_id=patient_id,
            encounter_synthea_id=safe_str(row.get("ENCOUNTER")),
            code=str(row.get("CODE", "")),
            description=str(row.get("DESCRIPTION", "")),
            start_date=parse_datetime(row.get("START")) or datetime.now(),
            stop_date=parse_datetime(row.get("STOP")),
            base_cost=safe_float(row.get("BASE_COST")),
            payer_coverage=safe_float(row.get("PAYER_COVERAGE")),
            total_cost=safe_float(row.get("TOTALCOST")),
            reason_code=safe_str(row.get("REASONCODE")),
            reason_description=safe_str(row.get("REASONDESCRIPTION")),
        )
        session.add(medication)
        count += 1

    session.commit()
    return count


def ingest_claims(session: Session, data_dir: Path) -> int:
    """Ingest claims.csv into the claims table."""
    filepath = data_dir / "claims.csv"
    if not filepath.exists():
        print("  ⚠️  claims.csv not found, skipping")
        return 0

    df = pd.read_csv(filepath)
    count = 0

    valid_patients = {p.synthea_id for p in session.query(Patient.synthea_id).all()}

    for _, row in df.iterrows():
        patient_id = str(row.get("PATIENTID", row.get("PATIENT", "")))
        if patient_id not in valid_patients:
            continue

        claim = Claim(
            synthea_id=str(row["Id"]),
            patient_synthea_id=patient_id,
            encounter_synthea_id=safe_str(
                row.get("APPOINTMENTID", row.get("ENCOUNTER"))
            ),
            diagnosis_code_1=safe_str(row.get("DIAGNOSIS1")),
            diagnosis_code_2=safe_str(row.get("DIAGNOSIS2")),
            procedure_code=safe_str(row.get("PROCEDURECODE")),
            department_id=safe_str(row.get("DEPARTMENTID")),
            outstanding_amount=safe_float(row.get("OUTSTANDING1", row.get("OUTSTANDING"))),
            last_billed_date=parse_date(row.get("LASTBILLEDDATE1", row.get("LASTBILLEDDATE"))),
            status=safe_str(row.get("CURRENTILLNESSDATE")) and "pending" or "pending",
        )
        session.add(claim)
        count += 1

    session.commit()
    return count


def main():
    parser = argparse.ArgumentParser(description="Ingest Synthea CSV data into PostgreSQL")
    parser.add_argument(
        "--data-dir",
        default="data/synthea_output",
        help="Directory containing Synthea CSV files",
    )
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop and recreate all tables before ingestion",
    )

    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.exists():
        print(f"❌ Data directory not found: {data_dir}")
        print("   Run 'python -m src.data.generate_synthea_data' first")
        return

    print("🗄️  Initializing database...")
    engine = init_db()

    if args.drop_existing:
        from src.database import Base

        print("  ⚠️  Dropping existing tables...")
        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)

    SessionFactory = get_session_factory()
    session = SessionFactory()

    try:
        print("\n📥 Ingesting data...")

        count = ingest_patients(session, data_dir)
        print(f"  ✅ Patients:    {count:>6,} rows")

        count = ingest_encounters(session, data_dir)
        print(f"  ✅ Encounters:  {count:>6,} rows")

        count = ingest_conditions(session, data_dir)
        print(f"  ✅ Conditions:  {count:>6,} rows")

        count = ingest_medications(session, data_dir)
        print(f"  ✅ Medications: {count:>6,} rows")

        count = ingest_claims(session, data_dir)
        print(f"  ✅ Claims:      {count:>6,} rows")

        print("\n✅ Data ingestion complete!")

    except Exception as e:
        session.rollback()
        print(f"\n❌ Error during ingestion: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
