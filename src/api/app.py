"""FastAPI application with GraphQL and REST endpoints.

Serves as the main entry point for the MediStream backend.
"""

from contextlib import asynccontextmanager
import io

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from strawberry.fastapi import GraphQLRouter

from src.api.schema import schema
from src.config import get_settings
from src.core.observability import init_phoenix
from src.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — initialize DB on startup."""
    settings = get_settings()
    print(f"🚀 MediStream starting in {settings.app_env} mode")
    init_db()
    # Start Phoenix tracing (silently skipped if Phoenix isn't running)
    phoenix_ok = init_phoenix()
    if phoenix_ok:
        print("🔭 Phoenix observability active — http://localhost:6006")
    else:
        print("📊 Phoenix not running — using in-memory metrics only")
    yield
    print("👋 MediStream shutting down")


app = FastAPI(
    title="MediStream API",
    description="Medical Automation Claims & Decision Support System",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount GraphQL
graphql_router = GraphQLRouter(schema)
app.include_router(graphql_router, prefix="/graphql")


# ── REST Endpoints ──────────────────────────────────────────────────────────


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "medistream"}


@app.get("/api/patients")
async def list_patients():
    """List patients for dropdowns."""
    from src.database import get_session_factory
    from src.data.models import Patient
    
    SessionFactory = get_session_factory()
    with SessionFactory() as session:
        patients = session.query(Patient).limit(100).all()
        return [
            {
                "syntheaId": p.synthea_id,
                "firstName": p.first_name,
                "lastName": p.last_name
            } for p in patients
        ]


@app.post("/api/voice/transcribe")
async def transcribe_voice(file: UploadFile = File(...)):
    """Transcribe voice input using Whisper ASR.

    Accepts an audio file, returns transcribed text.
    """
    from src.voice.asr import transcribe_audio
    import tempfile
    import os

    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = transcribe_audio(tmp_path)
        return {"text": result["text"], "language": result.get("language", "en")}
    finally:
        os.unlink(tmp_path)


@app.post("/api/agent/chat")
async def agent_chat(request: dict):
    """Send a message to the MediStream agent.

    Args:
        request: Dict with 'message' and optional 'patient_id'.

    Returns:
        Agent response with reasoning steps and sources.
    """
    from src.agent.graph import run_agent

    message = request.get("message", "")
    patient_id = request.get("patient_id")

    result = await run_agent(message, patient_id)
    return result


@app.get("/api/claims/pending")
async def get_pending_claims():
    """Get all claims pending human review (HITL queue)."""
    from src.core.human_in_the_loop import get_pending_reviews

    return get_pending_reviews()


@app.post("/api/claims/{claim_id}/approve")
async def approve_claim(claim_id: str, decision: dict):
    """Approve or deny a claim from the HITL queue."""
    from src.core.human_in_the_loop import process_review

    return process_review(claim_id, decision.get("approved", False), decision.get("notes", ""))


@app.post("/api/claims/batch-review/{patient_id}")
async def batch_review_patient(patient_id: str):
    """Batch auto-review all claims for a patient using risk scoring.

    Scores each claim 0-100:
    - < 30: auto-approved
    - 30-70: flagged for human review (HITL)
    - ≥ 70: auto-denied
    """
    from src.agent.claims_reviewer import batch_review_claims

    return batch_review_claims(patient_id)


@app.post("/api/claims/batch-review-all")
async def batch_review_all(params: dict | None = None):
    """Batch auto-review claims across multiple patients.

    Optional params:
    - limit_patients: max patients to process (default 10)
    - limit_claims: max claims per patient (default 50)
    """
    from src.agent.claims_reviewer import batch_review_all_patients

    params = params or {}
    return batch_review_all_patients(
        limit_patients=params.get("limit_patients", 10),
        limit_claims=params.get("limit_claims", 50),
    )


@app.post("/api/claims/csv-upload")
async def csv_upload(file: UploadFile = File(...)):
    """Upload a CSV of claims for batch auto-review."""
    import pandas as pd
    from src.agent.csv_claims_processor import process_csv_batch, parse_csv_overview

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    overview = parse_csv_overview(df)
    result = process_csv_batch(df)
    result["overview"] = overview
    return result


@app.post("/api/claims/csv-generate-sample")
async def csv_generate_sample(params: dict | None = None):
    """Generate a sample CSV from Synthea DB for demo."""
    from src.agent.csv_claims_processor import generate_sample_csv
    import pandas as pd

    n = (params or {}).get("n", 150)
    path = generate_sample_csv(n=n)
    df = pd.read_csv(path)
    return {"path": path, "rows": len(df), "csv_content": df.to_csv(index=False)}


@app.post("/api/claims/batch-chat")
async def batch_chat(request: dict):
    """Admin chat about batch processing results."""
    from src.agent.csv_claims_processor import answer_batch_question

    question = request.get("question", "")
    results = request.get("results", {})
    answer = answer_batch_question(question, results)
    return {"answer": answer}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)

