"""GraphQL schema using Strawberry.

Provides typed queries for patient records, encounters, conditions,
medications, and claims — the Enterprise-level GraphQL layer that
the JD specifically asks for.
"""

from datetime import date, datetime
from typing import Optional

import strawberry
from sqlalchemy.orm import Session

from src.data.models import (
    Claim as ClaimModel,
    Condition as ConditionModel,
    Encounter as EncounterModel,
    Medication as MedicationModel,
    Patient as PatientModel,
    ClinicalNote as ClinicalNoteModel,
)
from src.database import get_session_factory


# ── Strawberry Types ────────────────────────────────────────────────────────


@strawberry.type
class PatientType:
    synthea_id: str
    first_name: str
    last_name: str
    gender: str
    birth_date: Optional[date] = None
    race: Optional[str] = None
    ethnicity: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    healthcare_expenses: float = 0.0
    healthcare_coverage: float = 0.0
    income: float = 0.0


@strawberry.type
class EncounterType:
    synthea_id: str
    encounter_class: str
    description: Optional[str] = None
    start_date: Optional[datetime] = None
    stop_date: Optional[datetime] = None
    reason_description: Optional[str] = None
    total_claim_cost: float = 0.0
    payer_coverage: float = 0.0


@strawberry.type
class ConditionType:
    code: str
    description: str
    start_date: Optional[date] = None
    stop_date: Optional[date] = None


@strawberry.type
class MedicationType:
    code: str
    description: str
    start_date: Optional[datetime] = None
    stop_date: Optional[datetime] = None
    base_cost: float = 0.0
    total_cost: float = 0.0


@strawberry.type
class ClaimType:
    synthea_id: str
    diagnosis_code_1: Optional[str] = None
    diagnosis_code_2: Optional[str] = None
    procedure_code: Optional[str] = None
    outstanding_amount: float = 0.0
    last_billed_date: Optional[date] = None
    status: str = "pending"


@strawberry.type
class ClinicalNoteType:
    note_type: str
    content: str
    created_at: Optional[datetime] = None
    encounter_synthea_id: Optional[str] = None


@strawberry.type
class PatientFullRecord:
    """Complete patient record with all related data."""

    patient: PatientType
    encounters: list[EncounterType]
    conditions: list[ConditionType]
    medications: list[MedicationType]
    claims: list[ClaimType]
    clinical_notes: list[ClinicalNoteType]


# ── Helper Functions ────────────────────────────────────────────────────────


def _get_session() -> Session:
    """Get a new database session."""
    factory = get_session_factory()
    return factory()


def _model_to_patient_type(p: PatientModel) -> PatientType:
    return PatientType(
        synthea_id=p.synthea_id,
        first_name=p.first_name,
        last_name=p.last_name,
        gender=p.gender,
        birth_date=p.birth_date,
        race=p.race,
        ethnicity=p.ethnicity,
        city=p.city,
        state=p.state,
        healthcare_expenses=p.healthcare_expenses or 0.0,
        healthcare_coverage=p.healthcare_coverage or 0.0,
        income=p.income or 0.0,
    )


# ── Query ───────────────────────────────────────────────────────────────────


@strawberry.type
class Query:
    @strawberry.field(description="Get a patient by Synthea ID")
    def patient(self, synthea_id: str) -> Optional[PatientType]:
        session = _get_session()
        try:
            p = (
                session.query(PatientModel)
                .filter(PatientModel.synthea_id == synthea_id)
                .first()
            )
            return _model_to_patient_type(p) if p else None
        finally:
            session.close()

    @strawberry.field(description="List all patients (paginated)")
    def patients(self, limit: int = 20, offset: int = 0) -> list[PatientType]:
        session = _get_session()
        try:
            results = session.query(PatientModel).offset(offset).limit(limit).all()
            return [_model_to_patient_type(p) for p in results]
        finally:
            session.close()

    @strawberry.field(description="Search patients by name")
    def search_patients(self, name: str) -> list[PatientType]:
        session = _get_session()
        try:
            query = session.query(PatientModel).filter(
                (PatientModel.first_name.ilike(f"%{name}%"))
                | (PatientModel.last_name.ilike(f"%{name}%"))
            )
            results = query.limit(20).all()
            return [_model_to_patient_type(p) for p in results]
        finally:
            session.close()

    @strawberry.field(description="Get encounters for a patient")
    def encounters(self, patient_synthea_id: str) -> list[EncounterType]:
        session = _get_session()
        try:
            results = (
                session.query(EncounterModel)
                .filter(EncounterModel.patient_synthea_id == patient_synthea_id)
                .order_by(EncounterModel.start_date.desc())
                .all()
            )
            return [
                EncounterType(
                    synthea_id=e.synthea_id,
                    encounter_class=e.encounter_class,
                    description=e.description,
                    start_date=e.start_date,
                    stop_date=e.stop_date,
                    reason_description=e.reason_description,
                    total_claim_cost=e.total_claim_cost or 0.0,
                    payer_coverage=e.payer_coverage or 0.0,
                )
                for e in results
            ]
        finally:
            session.close()

    @strawberry.field(description="Get conditions for a patient")
    def conditions(self, patient_synthea_id: str) -> list[ConditionType]:
        session = _get_session()
        try:
            results = (
                session.query(ConditionModel)
                .filter(ConditionModel.patient_synthea_id == patient_synthea_id)
                .all()
            )
            return [
                ConditionType(
                    code=c.code,
                    description=c.description,
                    start_date=c.start_date,
                    stop_date=c.stop_date,
                )
                for c in results
            ]
        finally:
            session.close()

    @strawberry.field(description="Get claims for a patient")
    def claims(self, patient_synthea_id: str) -> list[ClaimType]:
        session = _get_session()
        try:
            results = (
                session.query(ClaimModel)
                .filter(ClaimModel.patient_synthea_id == patient_synthea_id)
                .all()
            )
            return [
                ClaimType(
                    synthea_id=c.synthea_id,
                    diagnosis_code_1=c.diagnosis_code_1,
                    diagnosis_code_2=c.diagnosis_code_2,
                    procedure_code=c.procedure_code,
                    outstanding_amount=c.outstanding_amount or 0.0,
                    last_billed_date=c.last_billed_date,
                    status=c.status or "pending",
                )
                for c in results
            ]
        finally:
            session.close()

    @strawberry.field(description="Get full patient record with all related data")
    def patient_full_record(self, synthea_id: str) -> Optional[PatientFullRecord]:
        session = _get_session()
        try:
            p = (
                session.query(PatientModel)
                .filter(PatientModel.synthea_id == synthea_id)
                .first()
            )
            if not p:
                return None

            encounters = (
                session.query(EncounterModel)
                .filter(EncounterModel.patient_synthea_id == synthea_id)
                .order_by(EncounterModel.start_date.desc())
                .all()
            )
            conditions = (
                session.query(ConditionModel)
                .filter(ConditionModel.patient_synthea_id == synthea_id)
                .all()
            )
            medications = (
                session.query(MedicationModel)
                .filter(MedicationModel.patient_synthea_id == synthea_id)
                .all()
            )
            claims = (
                session.query(ClaimModel)
                .filter(ClaimModel.patient_synthea_id == synthea_id)
                .all()
            )
            notes = (
                session.query(ClinicalNoteModel)
                .filter(ClinicalNoteModel.patient_synthea_id == synthea_id)
                .all()
            )

            return PatientFullRecord(
                patient=_model_to_patient_type(p),
                encounters=[
                    EncounterType(
                        synthea_id=e.synthea_id,
                        encounter_class=e.encounter_class,
                        description=e.description,
                        start_date=e.start_date,
                        stop_date=e.stop_date,
                        reason_description=e.reason_description,
                        total_claim_cost=e.total_claim_cost or 0.0,
                        payer_coverage=e.payer_coverage or 0.0,
                    )
                    for e in encounters
                ],
                conditions=[
                    ConditionType(
                        code=c.code,
                        description=c.description,
                        start_date=c.start_date,
                        stop_date=c.stop_date,
                    )
                    for c in conditions
                ],
                medications=[
                    MedicationType(
                        code=m.code,
                        description=m.description,
                        start_date=m.start_date,
                        stop_date=m.stop_date,
                        base_cost=m.base_cost or 0.0,
                        total_cost=m.total_cost or 0.0,
                    )
                    for m in medications
                ],
                claims=[
                    ClaimType(
                        synthea_id=c.synthea_id,
                        diagnosis_code_1=c.diagnosis_code_1,
                        diagnosis_code_2=c.diagnosis_code_2,
                        procedure_code=c.procedure_code,
                        outstanding_amount=c.outstanding_amount or 0.0,
                        last_billed_date=c.last_billed_date,
                        status=c.status or "pending",
                    )
                    for c in claims
                ],
                clinical_notes=[
                    ClinicalNoteType(
                        note_type=n.note_type,
                        content=n.content,
                        created_at=n.created_at,
                        encounter_synthea_id=n.encounter_synthea_id,
                    )
                    for n in notes
                ],
            )
        finally:
            session.close()


# ── Mutation ────────────────────────────────────────────────────────────────


@strawberry.type
class Mutation:
    @strawberry.mutation(description="Update claim status (human-in-the-loop approval)")
    def update_claim_status(self, claim_synthea_id: str, status: str) -> Optional[ClaimType]:
        session = _get_session()
        try:
            claim = (
                session.query(ClaimModel)
                .filter(ClaimModel.synthea_id == claim_synthea_id)
                .first()
            )
            if not claim:
                return None

            claim.status = status
            session.commit()

            return ClaimType(
                synthea_id=claim.synthea_id,
                diagnosis_code_1=claim.diagnosis_code_1,
                diagnosis_code_2=claim.diagnosis_code_2,
                procedure_code=claim.procedure_code,
                outstanding_amount=claim.outstanding_amount or 0.0,
                last_billed_date=claim.last_billed_date,
                status=claim.status,
            )
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


# ── Schema ──────────────────────────────────────────────────────────────────

schema = strawberry.Schema(query=Query, mutation=Mutation)
