"""SQLAlchemy ORM models for medical data.

Maps Synthea CSV output to relational tables for structured queries.
"""

import uuid
from datetime import date, datetime

from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from src.database import Base


class Patient(Base):
    """Patient demographics from Synthea patients.csv."""

    __tablename__ = "patients"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    synthea_id = Column(String(64), unique=True, nullable=False, index=True)
    birth_date = Column(Date, nullable=False)
    death_date = Column(Date, nullable=True)
    ssn = Column(String(11), nullable=True)
    first_name = Column(String(100), nullable=False)
    last_name = Column(String(100), nullable=False)
    gender = Column(String(1), nullable=False)
    race = Column(String(50), nullable=True)
    ethnicity = Column(String(50), nullable=True)
    address = Column(String(200), nullable=True)
    city = Column(String(100), nullable=True)
    state = Column(String(50), nullable=True)
    zip_code = Column(String(10), nullable=True)
    county = Column(String(100), nullable=True)
    healthcare_expenses = Column(Float, default=0.0)
    healthcare_coverage = Column(Float, default=0.0)
    income = Column(Float, default=0.0)

    # Relationships
    encounters = relationship("Encounter", back_populates="patient", cascade="all, delete-orphan")
    conditions = relationship("Condition", back_populates="patient", cascade="all, delete-orphan")
    medications = relationship("Medication", back_populates="patient", cascade="all, delete-orphan")
    claims = relationship("Claim", back_populates="patient", cascade="all, delete-orphan")
    clinical_notes = relationship(
        "ClinicalNote", back_populates="patient", cascade="all, delete-orphan"
    )


class Encounter(Base):
    """Patient encounters from Synthea encounters.csv."""

    __tablename__ = "encounters"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    synthea_id = Column(String(64), unique=True, nullable=False, index=True)
    patient_synthea_id = Column(
        String(64), ForeignKey("patients.synthea_id"), nullable=False, index=True
    )
    encounter_class = Column(String(50), nullable=False)
    code = Column(String(20), nullable=True)
    description = Column(Text, nullable=True)
    start_date = Column(DateTime, nullable=False)
    stop_date = Column(DateTime, nullable=True)
    reason_code = Column(String(20), nullable=True)
    reason_description = Column(Text, nullable=True)
    base_encounter_cost = Column(Float, default=0.0)
    total_claim_cost = Column(Float, default=0.0)
    payer_coverage = Column(Float, default=0.0)

    # Relationships
    patient = relationship("Patient", back_populates="encounters")


class Condition(Base):
    """Patient conditions/diagnoses from Synthea conditions.csv."""

    __tablename__ = "conditions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_synthea_id = Column(
        String(64), ForeignKey("patients.synthea_id"), nullable=False, index=True
    )
    encounter_synthea_id = Column(String(64), nullable=True, index=True)
    code = Column(String(20), nullable=False)
    description = Column(Text, nullable=False)
    start_date = Column(Date, nullable=False)
    stop_date = Column(Date, nullable=True)

    # Relationships
    patient = relationship("Patient", back_populates="conditions")


class Medication(Base):
    """Patient medications from Synthea medications.csv."""

    __tablename__ = "medications"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_synthea_id = Column(
        String(64), ForeignKey("patients.synthea_id"), nullable=False, index=True
    )
    encounter_synthea_id = Column(String(64), nullable=True, index=True)
    code = Column(String(20), nullable=False)
    description = Column(Text, nullable=False)
    start_date = Column(DateTime, nullable=False)
    stop_date = Column(DateTime, nullable=True)
    base_cost = Column(Float, default=0.0)
    payer_coverage = Column(Float, default=0.0)
    total_cost = Column(Float, default=0.0)
    reason_code = Column(String(20), nullable=True)
    reason_description = Column(Text, nullable=True)

    # Relationships
    patient = relationship("Patient", back_populates="medications")


class Claim(Base):
    """Insurance claims from Synthea claims.csv."""

    __tablename__ = "claims"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    synthea_id = Column(String(64), unique=True, nullable=False, index=True)
    patient_synthea_id = Column(
        String(64), ForeignKey("patients.synthea_id"), nullable=False, index=True
    )
    encounter_synthea_id = Column(String(64), nullable=True, index=True)
    diagnosis_code_1 = Column(String(50), nullable=True)
    diagnosis_code_2 = Column(String(50), nullable=True)
    procedure_code = Column(String(50), nullable=True)
    department_id = Column(String(50), nullable=True)
    patient_department_id = Column(String(50), nullable=True)
    primary_patient_insurance_id = Column(String(100), nullable=True)
    outstanding_amount = Column(Float, default=0.0)
    last_billed_date = Column(Date, nullable=True)
    status = Column(String(20), default="pending")  # pending, approved, denied, review

    # Relationships
    patient = relationship("Patient", back_populates="claims")


class ClinicalNote(Base):
    """Generated clinical notes (unstructured data for RAG)."""

    __tablename__ = "clinical_notes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    patient_synthea_id = Column(
        String(64), ForeignKey("patients.synthea_id"), nullable=False, index=True
    )
    encounter_synthea_id = Column(String(64), nullable=True, index=True)
    note_type = Column(String(50), nullable=False)  # progress, discharge, radiology, lab
    content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    entities_json = Column(Text, nullable=True)  # Extracted NER entities (JSON)

    # Relationships
    patient = relationship("Patient", back_populates="clinical_notes")
