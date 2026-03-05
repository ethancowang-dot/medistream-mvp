"""FastAPI application with GraphQL and REST endpoints.

Serves as the main entry point for the MediStream backend.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from strawberry.fastapi import GraphQLRouter

from src.api.schema import schema
from src.config import get_settings
from src.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — initialize DB on startup."""
    settings = get_settings()
    print(f"🚀 MediStream starting in {settings.app_env} mode")
    init_db()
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.api.app:app", host="0.0.0.0", port=8000, reload=True)
