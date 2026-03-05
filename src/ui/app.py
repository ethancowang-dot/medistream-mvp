"""MediStream Dashboard — Streamlit UI.

Provides a unified interface for:
1. Patient record lookup
2. Agent chat (text + voice)
3. Claims review queue (Human-in-the-Loop)
4. System observability metrics

Run: streamlit run src/ui/app.py
"""

import json
import asyncio

import httpx
import streamlit as st

# ── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="MediStream",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .status-pending { color: #f59e0b; font-weight: 600; }
    .status-approved { color: #10b981; font-weight: 600; }
    .status-denied { color: #ef4444; font-weight: 600; }
    .source-badge {
        background: #e0e7ff;
        color: #3730a3;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── API Client ──────────────────────────────────────────────────────────────

API_BASE = "http://localhost:8000"


def api_request(method: str, path: str, **kwargs) -> dict:
    """Make an API request to the backend."""
    try:
        with httpx.Client(timeout=30) as client:
            response = getattr(client, method)(f"{API_BASE}{path}", **kwargs)
            return response.json()
    except httpx.ConnectError:
        st.error("⚠️ Cannot connect to MediStream API. Is the backend running?")
        return {"error": "Connection failed"}
    except Exception as e:
        st.error(f"⚠️ API error: {e}")
        return {"error": str(e)}


def graphql_query(query: str, variables: dict = None) -> dict:
    """Execute a GraphQL query."""
    return api_request("post", "/graphql", json={"query": query, "variables": variables or {}})


# ── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown('<p class="main-header">🏥 MediStream</p>', unsafe_allow_html=True)
    st.caption("Medical Automation Claims & Decision Support")
    st.divider()

    page = st.radio(
        "Navigation",
        ["🤖 Agent Chat", "👤 Patient Lookup", "📋 Claims Review", "📊 Observability"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption("System Status")
    health = api_request("get", "/health")
    if health.get("status") == "healthy":
        st.success("✅ API Connected")
    else:
        st.error("❌ API Disconnected")


# ── Page: Agent Chat ────────────────────────────────────────────────────────

if page == "🤖 Agent Chat":
    st.header("🤖 MediStream Agent")
    st.caption("Ask questions about patients, claims eligibility, or medical guidelines.")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("steps"):
                with st.expander("🔍 Reasoning Steps"):
                    for step in msg["steps"]:
                        if step["type"] == "tool_call":
                            st.code(f"🔧 {step['tool']}({json.dumps(step['args'], indent=2)})")
                        else:
                            st.markdown(step.get("content", ""))

    # Optional patient context
    col1, col2 = st.columns([3, 1])
    with col2:
        patient_id = st.text_input("Patient ID (optional)", placeholder="e.g., abc-123...")

    # Chat input
    if prompt := st.chat_input("Ask MediStream..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("🧠 Thinking..."):
                result = api_request(
                    "post",
                    "/api/agent/chat",
                    json={"message": prompt, "patient_id": patient_id or None},
                )

                answer = result.get("answer", "Sorry, I couldn't process your request.")
                steps = result.get("steps", [])

                st.markdown(answer)

                if result.get("needs_human_review"):
                    st.warning("⚠️ This case has been flagged for human review.")

                if steps:
                    with st.expander("🔍 Reasoning Steps"):
                        for step in steps:
                            if step["type"] == "tool_call":
                                st.code(
                                    f"🔧 {step['tool']}({json.dumps(step.get('args', {}), indent=2)})"
                                )
                            else:
                                st.markdown(step.get("content", "")[:500])

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "steps": steps}
                )

    # Voice input
    st.divider()
    st.subheader("🎤 Voice Input")
    audio_file = st.file_uploader(
        "Upload audio for voice-based queries",
        type=["wav", "mp3", "m4a", "ogg"],
    )
    if audio_file and st.button("🎙️ Transcribe & Process"):
        with st.spinner("🎤 Transcribing..."):
            files = {"file": (audio_file.name, audio_file.getvalue())}
            result = api_request("post", "/api/voice/transcribe", files=files)
            if "text" in result:
                st.success(f"**Transcribed:** {result['text']}")
                st.info("💡 Copy the transcribed text to the chat input above to process it.")


# ── Page: Patient Lookup ────────────────────────────────────────────────────

elif page == "👤 Patient Lookup":
    st.header("👤 Patient Record Lookup")

    tab1, tab2 = st.tabs(["🔍 Search by Name", "🆔 Lookup by ID"])

    with tab1:
        search_name = st.text_input("Patient Name")
        if search_name:
            query = """
            query SearchPatients($name: String!) {
                searchPatients(name: $name) {
                    syntheaId firstName lastName gender birthDate
                    city state healthcareExpenses healthcareCoverage
                }
            }
            """
            result = graphql_query(query, {"name": search_name})
            patients = result.get("data", {}).get("searchPatients", [])

            if patients:
                st.dataframe(patients, use_container_width=True)
            else:
                st.info("No patients found.")

    with tab2:
        patient_id = st.text_input("Synthea Patient ID")
        if patient_id:
            query = """
            query GetFullRecord($id: String!) {
                patientFullRecord(syntheaId: $id) {
                    patient {
                        syntheaId firstName lastName gender birthDate
                        race ethnicity city state
                        healthcareExpenses healthcareCoverage income
                    }
                    conditions { code description startDate stopDate }
                    medications { code description baseCost totalCost }
                    encounters { encounterClass description startDate totalClaimCost }
                    claims { syntheaId diagnosisCode1 procedureCode outstandingAmount status }
                    clinicalNotes { noteType content createdAt }
                }
            }
            """
            result = graphql_query(query, {"id": patient_id})
            record = result.get("data", {}).get("patientFullRecord")

            if record:
                patient = record["patient"]
                st.subheader(f"{patient['firstName']} {patient['lastName']}")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Gender", patient.get("gender", "N/A"))
                col2.metric("DOB", str(patient.get("birthDate", "N/A"))[:10])
                col3.metric("Expenses", f"${patient.get('healthcareExpenses', 0):,.0f}")
                col4.metric("Coverage", f"${patient.get('healthcareCoverage', 0):,.0f}")

                tab_conds, tab_meds, tab_enc, tab_claims, tab_notes = st.tabs(
                    ["Conditions", "Medications", "Encounters", "Claims", "Clinical Notes"]
                )

                with tab_conds:
                    if record["conditions"]:
                        st.dataframe(record["conditions"], use_container_width=True)
                    else:
                        st.info("No conditions recorded.")

                with tab_meds:
                    if record["medications"]:
                        st.dataframe(record["medications"], use_container_width=True)
                    else:
                        st.info("No medications recorded.")

                with tab_enc:
                    if record["encounters"]:
                        st.dataframe(record["encounters"][:20], use_container_width=True)
                    else:
                        st.info("No encounters recorded.")

                with tab_claims:
                    if record["claims"]:
                        st.dataframe(record["claims"], use_container_width=True)
                    else:
                        st.info("No claims recorded.")

                with tab_notes:
                    for note in record.get("clinicalNotes", []):
                        with st.expander(f"📝 {note['noteType']} — {note.get('createdAt', 'N/A')[:10]}"):
                            st.markdown(note["content"])
            else:
                st.warning("Patient not found.")


# ── Page: Claims Review (HITL) ─────────────────────────────────────────────

elif page == "📋 Claims Review":
    st.header("📋 Claims Review Queue")
    st.caption("Human-in-the-Loop: Review and approve/deny flagged cases.")

    pending = api_request("get", "/api/claims/pending")

    if isinstance(pending, list) and len(pending) > 0:
        for item in pending:
            with st.expander(
                f"{'🔴' if item.get('priority') == 'urgent' else '🟡'} "
                f"Review {item['review_id']} — {item['case_type']}"
            ):
                st.markdown(f"**Patient ID:** {item.get('patient_id', 'N/A')}")
                st.markdown(f"**Priority:** {item.get('priority', 'normal')}")
                st.markdown(f"**Created:** {item.get('created_at', 'N/A')}")
                st.divider()
                st.markdown("**Agent Reasoning:**")
                st.markdown(item.get("description", "No description"))

                if item.get("agent_context"):
                    with st.expander("View Agent Context"):
                        for msg in item["agent_context"]:
                            st.markdown(f"> {msg.get('content', '')[:500]}")

                col1, col2 = st.columns(2)
                notes = st.text_area(
                    "Reviewer Notes", key=f"notes_{item['review_id']}"
                )

                with col1:
                    if st.button("✅ Approve", key=f"approve_{item['review_id']}"):
                        result = api_request(
                            "post",
                            f"/api/claims/{item['review_id']}/approve",
                            json={"approved": True, "notes": notes},
                        )
                        st.success("Approved!")
                        st.rerun()

                with col2:
                    if st.button("❌ Deny", key=f"deny_{item['review_id']}"):
                        result = api_request(
                            "post",
                            f"/api/claims/{item['review_id']}/approve",
                            json={"approved": False, "notes": notes},
                        )
                        st.error("Denied.")
                        st.rerun()
    else:
        st.success("✅ No pending reviews. All clear!")


# ── Page: Observability ─────────────────────────────────────────────────────

elif page == "📊 Observability":
    st.header("📊 System Observability")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Arize Phoenix")
        st.markdown(
            "Phoenix provides detailed LLM tracing, RAG evaluation, and performance monitoring."
        )
        st.link_button("🔭 Open Phoenix Dashboard", "http://localhost:6006")

    with col2:
        st.subheader("GraphQL Playground")
        st.markdown("Explore the GraphQL API interactively.")
        st.link_button("🔗 Open GraphQL Playground", "http://localhost:8000/graphql")

    st.divider()
    st.subheader("In-Memory Metrics")
    st.caption("Real-time metrics from the current session")

    try:
        from src.core.observability import get_metrics_summary

        metrics = get_metrics_summary()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("LLM Calls", metrics["llm"]["total_calls"])
        col2.metric("Total Tokens", f"{metrics['llm']['total_tokens']:,}")
        col3.metric("Agent Runs", metrics["agent"]["total_runs"])
        col4.metric("Errors", metrics["errors"]["total"])

        col1, col2, col3 = st.columns(3)
        col1.metric("RAG Retrievals", metrics["rag"]["total_retrievals"])
        col2.metric("Pending Reviews", metrics["agent"]["needs_review_count"])
        col3.metric(
            "Avg Latency",
            f"{metrics['llm']['avg_latency_ms']:.0f}ms",
        )
    except Exception:
        st.info("Metrics will appear once the system processes requests.")
