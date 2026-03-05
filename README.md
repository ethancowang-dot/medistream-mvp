# 🏥 MediStream — Medical Automation Claims & Decision Support System

> An end-to-end AI-powered medical claims automation system demonstrating **RAG**, **Agentic Workflows**, **Function Calling**, **Voice AI**, **GraphQL**, **PyTorch NER**, **Fault Tolerance**, and **Observability**.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-purple.svg)](https://github.com/langchain-ai/langgraph)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)

---

## 🎯 What This Project Demonstrates

| Capability | Implementation | JD Mapping |
|------------|---------------|------------|
| **RAG Pipeline** | ChromaDB + OpenAI embeddings + source grounding | "Design and deploy RAG pipelines that retrieve from structured and unstructured healthcare data" |
| **Agentic Workflow** | LangGraph state machine with reasoning loop | "Build agentic workflows using function calling, tool orchestration, and reasoning loops" |
| **Function Calling** | 4 LangChain tools (patient query, RAG search, eligibility check, NER) | "Trigger downstream actions (updates, workflows, notifications)" |
| **Voice AI** | Whisper ASR → NLU intent extraction → Agent action | "Train and improve Voice AI systems (ASR → NLU → action → response)" |
| **GraphQL API** | FastAPI + Strawberry with typed queries & mutations | "Integrate AI workflows into backend systems using APIs, events, and GraphQL" |
| **PyTorch Fine-tuning** | BioBERT NER for medical entity extraction | "Develop and iterate on prompting, evaluation, and fine-tuning strategies" |
| **Fault Tolerance** | Retry with exponential backoff, JSON output validation | "Design fault-tolerant systems with observability, retries" |
| **Human-in-the-Loop** | Approval queue for high-risk claims | "Human-in-the-loop fallbacks" |
| **Observability** | Arize Phoenix tracing + in-memory metrics | "Own AI services from prototype → production → monitoring" |
| **Containerization** | Docker + docker-compose | "Deploy and scale AI services on Kubernetes" |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                       │
│   [Agent Chat] [Patient Lookup] [Claims Review] [Metrics]   │
└──────┬──────────────┬──────────────┬──────────────┬─────────┘
       │              │              │              │
┌──────▼──────┐ ┌─────▼─────┐ ┌─────▼─────┐ ┌─────▼─────┐
│ REST API    │ │ GraphQL   │ │ Voice API │ │ Phoenix   │
│ /api/agent  │ │ /graphql  │ │ /api/voice│ │ :6006     │
└──────┬──────┘ └─────┬─────┘ └─────┬─────┘ └───────────┘
       │              │              │
┌──────▼──────────────▼──────────────▼──────┐
│           LangGraph Agent                  │
│   ┌─────┐  ┌─────┐  ┌─────┐  ┌────────┐  │
│   │Query│  │ RAG │  │Check│  │  NER   │  │
│   │ SQL │  │Search│  │Elig.│  │BioBERT │  │
│   └──┬──┘  └──┬──┘  └──┬──┘  └───┬────┘  │
└──────┼────────┼────────┼─────────┼────────┘
       │        │        │         │
┌──────▼──┐ ┌───▼───┐ ┌──▼──┐ ┌───▼────┐
│PostgreSQL│ │ChromaDB│ │Rules│ │PyTorch │
│ (Struct.)│ │(Vector)│ │     │ │ Model  │
└─────────┘ └───────┘ └─────┘ └────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- OpenAI API key

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/MediStream-MVP.git
cd MediStream-MVP

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Start Infrastructure

```bash
# Start PostgreSQL, ChromaDB, and Phoenix
docker-compose up -d

# Verify services
docker-compose ps
```

### 3. Load Data

```bash
# Download Synthea synthetic patient data
python -m src.data.generate_synthea_data

# Ingest into PostgreSQL
python -m src.data.ingest_to_postgres --data-dir data/synthea_output

# Generate clinical notes (requires OpenAI API key)
python -m src.data.generate_clinical_notes --limit 50

# Embed clinical notes into ChromaDB
python -m src.rag.embeddings
```

### 4. (Optional) Train NER Model

```bash
# Fine-tune BioBERT for medical NER
python -m src.ml.ner_model --mode train --epochs 5
```

### 5. Run the Application

```bash
# Terminal 1: Start FastAPI backend
uvicorn src.api.app:app --reload --port 8000

# Terminal 2: Start Streamlit dashboard
streamlit run src/ui/app.py --server.port 8501
```

### 6. Access

| Service | URL |
|---------|-----|
| **Streamlit Dashboard** | http://localhost:8501 |
| **GraphQL Playground** | http://localhost:8000/graphql |
| **Phoenix Observability** | http://localhost:6006 |
| **API Docs** | http://localhost:8000/docs |

---

## 📁 Project Structure

```
MediStream-MVP/
├── src/
│   ├── api/                  # FastAPI + GraphQL API
│   │   ├── app.py            # FastAPI application
│   │   └── schema.py         # Strawberry GraphQL schema
│   ├── agent/                # LangGraph Agentic Workflow
│   │   ├── graph.py          # State machine with reasoning loop
│   │   ├── tools.py          # Function calling tools
│   │   └── prompts.py        # System prompts
│   ├── rag/                  # RAG Pipeline
│   │   ├── embeddings.py     # Chunking & embedding pipeline
│   │   └── retriever.py      # Retrieval chain with source grounding
│   ├── ml/                   # PyTorch ML Module
│   │   ├── ner_model.py      # BioBERT NER fine-tuning
│   │   └── ner_inference.py  # Entity extraction inference
│   ├── voice/                # Voice AI Pipeline
│   │   ├── asr.py            # Whisper ASR
│   │   └── nlu.py            # Intent extraction
│   ├── core/                 # Infrastructure
│   │   ├── retry.py          # Fault-tolerant retry logic
│   │   ├── observability.py  # Phoenix tracing & metrics
│   │   └── human_in_the_loop.py  # HITL approval queue
│   ├── data/                 # Data Pipeline
│   │   ├── models.py         # SQLAlchemy ORM models
│   │   ├── generate_synthea_data.py
│   │   ├── ingest_to_postgres.py
│   │   └── generate_clinical_notes.py
│   ├── ui/                   # Streamlit Dashboard
│   │   └── app.py
│   ├── config.py             # Pydantic Settings
│   └── database.py           # SQLAlchemy connection
├── tests/
│   ├── test_data_ingestion.py
│   ├── test_ner.py
│   └── test_core.py
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## 🧪 Testing

```bash
# Run all tests
pytest -v

# Run with coverage
pytest --cov=src --cov-report=html
```

---

## 📊 Data Sources

| Source | Type | License | Usage |
|--------|------|---------|-------|
| [Synthea](https://synthetichealth.github.io/synthea/) | Synthetic patients (CSV/FHIR) | Apache 2.0 | Primary: structured patient data |
| [MIMIC-IV Demo](https://physionet.org/content/mimic-iv-demo/2.2/) | Real de-identified records | PhysioNet Open | Extension: real clinical patterns |
| [CMS SynPUF](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files) | Synthetic Medicare claims | Public Domain | Reference: billing/claims structure |

---

## 🔑 Key Design Decisions

### Grounded Answers (Anti-Hallucination)
Every agent response is grounded in retrieved data with explicit source citations. The RAG pipeline returns confidence levels and source documents, and the agent is instructed never to fabricate medical information.

### Enterprise GraphQL Layer
Instead of direct SQL queries, the agent accesses data through a GraphQL API — mimicking real enterprise architecture where AI systems integrate with existing backend services.

### Human-in-the-Loop for High-Risk Decisions
Claims involving ambiguous diagnoses or high-value procedures are automatically flagged for human review, with full agent reasoning context preserved.

---

## 📄 License

MIT License — for educational and portfolio purposes.
