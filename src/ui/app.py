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
    /* Agent chat bubble styles */
    .agent-chat-bubble {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.6rem 1rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
        max-width: 90%;
        line-height: 1.4;
    }
    .user-chat-bubble {
        background: #f0f2f6;
        color: #1f2937;
        padding: 0.6rem 1rem;
        border-radius: 1rem;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
        max-width: 90%;
        margin-left: auto;
        text-align: right;
        line-height: 1.4;
    }
    .agent-chat-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 0.8rem;
        border-radius: 0.5rem;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
        text-align: center;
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
    st.header("📋 Claims Adjudication Center")
    st.caption("AI-Powered Auto-Review with Human-in-the-Loop Safeguards.")

    tab_batch, tab_queue = st.tabs(["⚡ Batch Auto-Adjudication", "👤 HITL Review Queue"])

    with tab_batch:
        st.subheader("⚡ CSV Batch Auto-Adjudication")
        st.markdown(
            "Upload a CSV of insurance claims or applications. "
            "The AI agent will process each record through the **6-factor hybrid risk model** "
            "(Rules + SNOMED Mapping + XGBoost ML) and auto-adjudicate."
        )

        # ── Phase A: Upload & Overview ──────────────────────────────
        import pandas as pd
        import io as _io

        col_upload, col_sample = st.columns([3, 1])

        with col_upload:
            uploaded_file = st.file_uploader(
                "📄 Upload Claims CSV",
                type=["csv"],
                help="CSV with columns: claim_id, patient_id, diagnosis_code, procedure_code, claim_amount",
            )

        with col_sample:
            st.write(" ")
            st.write(" ")
            if st.button("📥 Generate Sample CSV", use_container_width=True):
                with st.spinner("🤖 Agent is generating sample claims from Synthea DB..."):
                    sample_result = api_request("post", "/api/claims/csv-generate-sample", json={"n": 150})
                    if "csv_content" in sample_result:
                        st.session_state["generated_csv"] = sample_result["csv_content"]
                        st.session_state["generated_csv_rows"] = sample_result["rows"]
                        # Clear any previous batch results
                        st.session_state.pop("batch_result", None)
                        st.session_state.pop("batch_chat_history", None)
                        st.rerun()

        # Determine the active CSV data source (uploaded file or generated)
        df = None
        csv_bytes = None

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            uploaded_file.seek(0)
            csv_bytes = uploaded_file.getvalue()
            # Clear generated CSV if user uploads a new file
            st.session_state.pop("generated_csv", None)
        elif "generated_csv" in st.session_state:
            csv_text = st.session_state["generated_csv"]
            df = pd.read_csv(_io.StringIO(csv_text))
            csv_bytes = csv_text.encode("utf-8")

        # If we have data (from either source), show overview
        if df is not None:
            source_label = "uploaded" if uploaded_file else "generated"
            st.divider()

            # Agent greeting
            st.info(
                f"🤖 **Agent**: Loaded **{len(df)}** claims "
                f"(source: {'uploaded file' if uploaded_file else 'auto-generated'}).  "
                f"Review the data overview below, then click **🚀 Start Agent Review** to begin."
            )

            st.markdown("### 📊 Data Overview")

            # Overview metrics
            o1, o2, o3, o4 = st.columns(4)
            o1.metric("Total Claims", len(df))
            o2.metric("Unique Patients", df["patient_id"].nunique() if "patient_id" in df.columns else "N/A")
            o3.metric("Avg Amount", f"${df['claim_amount'].mean():,.0f}" if "claim_amount" in df.columns else "N/A")
            o4.metric("Total Amount", f"${df['claim_amount'].sum():,.0f}" if "claim_amount" in df.columns else "N/A")

            # Top diagnosis codes
            if "diagnosis_code" in df.columns:
                with st.expander("🔍 Diagnosis Code Distribution"):
                    diag_counts = df["diagnosis_code"].value_counts().head(10)
                    st.bar_chart(diag_counts)

            # Preview table
            with st.expander("📋 Preview Data (first 10 rows)", expanded=True):
                st.dataframe(df.head(10), use_container_width=True)

            # Download button (for generated data)
            if "generated_csv" in st.session_state:
                st.download_button(
                    "📥 Download Sample CSV",
                    data=st.session_state["generated_csv"],
                    file_name="sample_claims_batch.csv",
                    mime="text/csv",
                )

            st.divider()

            # ── Phase B: Processing ────────────────────────────────────
            if st.button("🚀 Start Agent Review", type="primary", use_container_width=True):
                st.session_state.pop("batch_result", None)
                st.session_state.pop("batch_chat_history", None)

                with st.status("🤖 Agent is adjudicating claims...", expanded=True) as status:
                    st.write(f"Processing {len(df)} claims through 6-factor risk model...")
                    st.write("Factors: Coverage ratio · Condition match · Prior claims · Amount · SNOMED→ICD-10 · XGBoost ML")

                    # Upload CSV bytes to the API
                    try:
                        with httpx.Client(timeout=120) as client:
                            files = {"file": ("claims.csv", csv_bytes, "text/csv")}
                            resp = client.post(f"{API_BASE}/api/claims/csv-upload", files=files)
                            batch_result = resp.json()
                    except Exception as e:
                        st.error(f"Processing failed: {e}")
                        batch_result = None

                    if batch_result and "error" not in batch_result:
                        status.update(label="✅ Processing Complete!", state="complete", expanded=False)
                        st.session_state["batch_result"] = batch_result
                        st.rerun()
                    else:
                        status.update(label="❌ Processing Failed", state="error")
                        if batch_result:
                            st.error(batch_result.get("error", "Unknown error"))


            # ── Phase C: Results Dashboard ─────────────────────────────
            if "batch_result" in st.session_state:
                batch_result = st.session_state["batch_result"]
                stats = batch_result.get("stats", {})
                results = batch_result.get("results", [])

                st.divider()
                st.markdown("### 📊 Adjudication Results")
                st.balloons()

                # Top metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("✅ Auto-Approved", stats.get("auto_approved", 0),
                          f"{batch_result.get('approval_rate', 0)}%")
                m2.metric("❌ Auto-Denied", stats.get("auto_denied", 0),
                          f"{batch_result.get('denial_rate', 0)}%")
                m3.metric("🟡 Human Review", stats.get("pending_review", 0),
                          f"{batch_result.get('hitl_rate', 0)}%")
                m4.metric("⏱ Processing Time", f"{batch_result.get('total_latency_ms', 0)/1000:.1f}s",
                          f"Avg risk: {batch_result.get('avg_risk_score', 0)}")

                # Charts row
                chart_col, table_col = st.columns([1, 2])

                with chart_col:
                    st.markdown("#### Decision Distribution")
                    import plotly.express as px

                    pie_data = pd.DataFrame({
                        "Decision": ["Auto-Approved", "Auto-Denied", "HITL Review"],
                        "Count": [
                            stats.get("auto_approved", 0),
                            stats.get("auto_denied", 0),
                            stats.get("pending_review", 0),
                        ],
                    })
                    fig = px.pie(
                        pie_data, names="Decision", values="Count",
                        color="Decision",
                        color_discrete_map={
                            "Auto-Approved": "#10b981",
                            "Auto-Denied": "#ef4444",
                            "HITL Review": "#f59e0b",
                        },
                        hole=0.4,
                    )
                    fig.update_layout(
                        margin=dict(t=20, b=20, l=20, r=20),
                        height=300,
                        showlegend=True,
                        legend=dict(orientation="h", y=-0.1),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with table_col:
                    st.markdown("#### Results Table")
                    # Build display table
                    display_rows = []
                    for r in results:
                        decision_icon = {"auto_approved": "✅", "auto_denied": "❌", "pending_review": "🟡"}.get(r["decision"], "")
                        display_rows.append({
                            "Claim ID": r["claim_id"][:12] + "...",
                            "Patient": r.get("patient_name", "")[:20],
                            "Diagnosis": r.get("diagnosis_code", ""),
                            "Amount": f"${r.get('claim_amount', 0):,.0f}",
                            "Risk": r["risk_score"],
                            "Decision": f"{decision_icon} {r['decision'].replace('_', ' ').title()}",
                        })
                    display_df = pd.DataFrame(display_rows)
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        height=300,
                        column_config={
                            "Risk": st.column_config.ProgressColumn(
                                min_value=0, max_value=100, format="%d"
                            ),
                        },
                    )

                # Per-claim detail expanders
                with st.expander("🔍 View Per-Claim Reasoning (click to expand)"):
                    # Sort by risk score descending
                    sorted_results = sorted(results, key=lambda x: x["risk_score"], reverse=True)
                    for r in sorted_results[:20]:
                        decision_icon = {"auto_approved": "✅", "auto_denied": "❌", "pending_review": "🟡"}.get(r["decision"], "")
                        with st.container(border=True):
                            c1, c2 = st.columns([3, 1])
                            with c1:
                                st.markdown(
                                    f"**{decision_icon} {r['claim_id'][:16]}** — "
                                    f"Patient: {r.get('patient_name', 'N/A')} — "
                                    f"${r.get('claim_amount', 0):,.0f}"
                                )
                                for reason in r.get("reasoning", [])[:4]:
                                    st.caption(f"  • {reason}")
                            with c2:
                                st.metric("Risk Score", f"{r['risk_score']}/100")

                # Export button
                export_rows = [{
                    "claim_id": r["claim_id"],
                    "patient_id": r["patient_id"],
                    "patient_name": r.get("patient_name", ""),
                    "diagnosis_code": r.get("diagnosis_code", ""),
                    "claim_amount": r.get("claim_amount", 0),
                    "risk_score": r["risk_score"],
                    "decision": r["decision"],
                    "reasoning": "; ".join(r.get("reasoning", [])[:3]),
                } for r in results]
                export_df = pd.DataFrame(export_rows)
                st.download_button(
                    "📥 Export Results CSV",
                    data=export_df.to_csv(index=False),
                    file_name="adjudication_results.csv",
                    mime="text/csv",
                )

                # ── Embedded Agent Chat ────────────────────────────────
                st.divider()
                st.markdown("### 💬 Agent Assistant")
                st.caption("Ask the agent about the batch results — e.g. 'Which claims were denied?', 'Top 5 highest risk?', 'Summary'")

                # Chat history in session state
                if "batch_chat_history" not in st.session_state:
                    st.session_state["batch_chat_history"] = []

                # Display previous messages
                for msg in st.session_state["batch_chat_history"]:
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])

                # Chat input
                if prompt := st.chat_input("Ask Agent about this batch...", key="batch_chat_input"):
                    # Show user message
                    st.session_state["batch_chat_history"].append({"role": "user", "content": prompt})
                    with st.chat_message("user"):
                        st.markdown(prompt)

                    # Get agent response
                    with st.chat_message("assistant"):
                        with st.spinner("Agent is analyzing..."):
                            chat_resp = api_request(
                                "post", "/api/claims/batch-chat",
                                json={"question": prompt, "results": batch_result}
                            )
                            answer = chat_resp.get("answer", "Sorry, I couldn't process that question.")
                            st.markdown(answer)

                    st.session_state["batch_chat_history"].append({"role": "assistant", "content": answer})


    with tab_queue:
        st.subheader("👤 Human-in-the-Loop Queue")
        pending = api_request("get", "/api/claims/pending")

        if isinstance(pending, list) and len(pending) > 0:
            for item in pending:
                # Extract extended context if available (from our new hybrid model)
                description = item.get("description", "No description")

                with st.expander(
                    f"{'🔴' if item.get('priority') == 'urgent' else '🟡'} "
                    f"Review {item['review_id']} — {item['case_type']}"
                ):
                    st.markdown(f"**Patient ID:** `{item.get('patient_id', 'N/A')}`")

                    # Layout for metrics
                    m1, m2, m3 = st.columns(3)
                    m1.markdown(f"**Priority:**\n{item.get('priority', 'normal').upper()}")
                    m2.markdown(f"**Created:**\n{item.get('created_at', 'N/A')[:10]}")

                    # Try to parse factors from description or agent_context if available
                    # For the demo, we'll look for specific markers in the description
                    st.divider()

                    c1, c2 = st.columns([2, 1])
                    with c1:
                        st.markdown("#### 🤖 Agent Reasoning")
                        st.info(description)

                        # Look for XGBoost detail
                        if "ML model" in description:
                            st.markdown("##### 🌲 XGBoost Insights")
                            if "↑ risk" in description:
                                st.warning(f"ML Model detected high risk patterns. Factors: {description.split('|')[-1] if '|' in description else ''}")

                    with c2:
                        # Visualize Risk Gauge (simple CSS)
                        # We try to extract a numeric score from the description if possible
                        import re
                        score_match = re.search(r"scored (\d+)/100", description)
                        score = int(score_match.group(1)) if score_match else 50

                        st.markdown("#### 📊 Risk Identity")
                        st.markdown(f"**Composite Score: {score}/100**")
                        st.progress(score / 100)

                        if score > 60:
                            st.error("High Risk")
                        elif score > 30:
                            st.warning("Moderate Risk")

                        # Code Compliance indicator
                        if "✅ Code compliant" in description:
                            st.success("✅ SNOMED→ICD-10 Validated")
                        elif "❌ Code non-compliant" in description:
                            st.error("❌ Diagnosis Mismatch")

                    st.divider()
                    notes = st.text_area(
                        "Adjudicator Decision Notes", key=f"notes_{item['review_id']}",
                        placeholder="Explain why you are approving or denying this claim..."
                    )

                    b1, b2, _ = st.columns([1, 1, 2])
                    with b1:
                        if st.button("✅ Approve Claim", key=f"approve_{item['review_id']}", use_container_width=True):
                            api_request(
                                "post",
                                f"/api/claims/{item['review_id']}/approve",
                                json={"approved": True, "notes": notes},
                            )
                            st.success("Claim Approved!")
                            st.rerun()

                    with b2:
                        if st.button("❌ Deny Claim", key=f"deny_{item['review_id']}", use_container_width=True):
                            api_request(
                                "post",
                                f"/api/claims/{item['review_id']}/approve",
                                json={"approved": False, "notes": notes},
                            )
                            st.error("Claim Denied.")
                            st.rerun()
        else:
            st.success("✅ No pending reviews. All clear!")



# ── Page: Observability ─────────────────────────────────────────────────────

elif page == "📊 Observability":
    st.header("📊 System Observability")

    # ── Phoenix Status ────────────────────────────────────────
    try:
        from src.core.observability import is_phoenix_active, get_metrics_summary
        metrics = get_metrics_summary()
        phoenix_info = metrics.get("phoenix", {})

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🔭 Arize Phoenix")
            if phoenix_info.get("active"):
                st.success("✅ Phoenix Connected")
            else:
                st.warning("⚠️ Phoenix Not Running")
                with st.expander("How to start Phoenix"):
                    st.code("docker compose up -d  # starts Phoenix on port 6006", language="bash")
            st.markdown(
                "Phoenix provides LLM tracing, **hallucination detection**, "
                "retrieval relevance scoring, and grounding evaluation."
            )
            st.link_button("🔭 Open Phoenix Dashboard", phoenix_info.get("url", "http://localhost:6006"))

        with col2:
            st.subheader("🔗 GraphQL Playground")
            st.markdown("Explore the GraphQL API interactively.")
            st.link_button("🔗 Open GraphQL Playground", "http://localhost:8000/graphql")

    except Exception:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🔭 Arize Phoenix")
            st.warning("⚠️ Phoenix Not Running")
            st.link_button("🔭 Open Phoenix Dashboard", "http://localhost:6006")
        with col2:
            st.subheader("🔗 GraphQL Playground")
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


# ── Floating Agent Chat Widget (Bottom-Right) ──────────────────────────────
# Self-contained HTML/CSS/JS chat bubble injected into every page

import json as _json

# Determine context-aware greeting
_greeting = "👋 Hi! I'm MediStream Agent. Upload a claims CSV or generate sample data, and I'll analyze the risk automatically."
_has_results = False
if "batch_result" in st.session_state:
    _br = st.session_state["batch_result"]
    _stats = _br.get("stats", {})
    _greeting = (
        f"✅ Batch review complete! {_br.get('total_processed', 0)} claims processed. "
        f"Approved {_stats.get('auto_approved', 0)} · Denied {_stats.get('auto_denied', 0)} · "
        f"HITL {_stats.get('pending_review', 0)}. Ask me anything!"
    )
    _has_results = True
elif "generated_csv" in st.session_state:
    _greeting = "📄 Claims data loaded. Click Start Agent Review to begin, or ask me a question."

_notification_count = 1  # Start with 1 greeting notification
if _has_results:
    _notification_count = _stats.get("pending_review", 0) or 1

# Serialize batch result for the JS widget (lightweight version)
_batch_json = "{}"
if "batch_result" in st.session_state:
    _lite = {
        "total_processed": st.session_state["batch_result"].get("total_processed", 0),
        "stats": st.session_state["batch_result"].get("stats", {}),
        "approval_rate": st.session_state["batch_result"].get("approval_rate", 0),
        "denial_rate": st.session_state["batch_result"].get("denial_rate", 0),
        "hitl_rate": st.session_state["batch_result"].get("hitl_rate", 0),
        "avg_risk_score": st.session_state["batch_result"].get("avg_risk_score", 0),
        "results": st.session_state["batch_result"].get("results", []),
    }
    _batch_json = _json.dumps(_lite, ensure_ascii=False)


# Inject into parent document (escape iframe)
_injection_script = f"""
<script>
(function() {{
  const parentDoc = window.parent.document;

  // Clean up previous injection (Streamlit reruns create new iframes)
  const oldFab = parentDoc.getElementById('agent-fab');
  if (oldFab) oldFab.parentElement.remove();
  const oldStyle = parentDoc.getElementById('agent-chat-style');
  if (oldStyle) oldStyle.remove();

  // Inject CSS
  const style = parentDoc.createElement('style');
  style.id = 'agent-chat-style';
  style.textContent = `
    #agent-fab {{
      position: fixed;
      bottom: 28px;
      right: 28px;
      width: 60px;
      height: 60px;
      border-radius: 50%;
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 28px;
      cursor: pointer;
      box-shadow: 0 4px 20px rgba(102, 126, 234, 0.5);
      z-index: 99999;
      transition: transform 0.2s, box-shadow 0.2s;
      user-select: none;
    }}
    #agent-fab:hover {{ transform: scale(1.1); box-shadow: 0 6px 28px rgba(102, 126, 234, 0.7); }}
    #agent-badge {{
      position: absolute; top: -4px; right: -4px;
      background: #ef4444; color: white; font-size: 12px; font-weight: 700;
      min-width: 20px; height: 20px; border-radius: 10px;
      display: flex; align-items: center; justify-content: center; padding: 0 5px;
    }}
    #agent-chat-panel {{
      display: none; position: fixed; bottom: 100px; right: 28px;
      width: 380px; max-height: 520px; background: white;
      border-radius: 16px; box-shadow: 0 8px 40px rgba(0,0,0,0.15);
      z-index: 99998; flex-direction: column; overflow: hidden;
      border: 1px solid #e5e7eb;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    #agent-chat-hdr {{
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white; padding: 14px 18px; font-weight: 600; font-size: 15px;
      display: flex; justify-content: space-between; align-items: center;
    }}
    #agent-close {{ cursor: pointer; font-size: 18px; opacity: 0.8; }}
    #agent-close:hover {{ opacity: 1; }}
    #agent-chat-body {{
      flex: 1; overflow-y: auto; padding: 14px; max-height: 320px; background: #fafbfc;
    }}
    .agent-msg {{
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white; padding: 10px 14px; border-radius: 16px 16px 16px 4px;
      margin-bottom: 8px; font-size: 13px; line-height: 1.5; max-width: 88%;
      word-wrap: break-word; white-space: pre-line;
    }}
    .user-msg {{
      background: #e8eaed; color: #1f2937; padding: 10px 14px;
      border-radius: 16px 16px 4px 16px; margin-bottom: 8px; font-size: 13px;
      line-height: 1.5; max-width: 88%; margin-left: auto; text-align: right;
    }}
    #agent-quick-actions {{
      display: flex; gap: 6px; padding: 8px 14px; flex-wrap: wrap;
      border-top: 1px solid #f0f0f0; background: white;
    }}
    .quick-chip {{
      background: #f3f4f6; border: 1px solid #e5e7eb; border-radius: 20px;
      padding: 5px 12px; font-size: 12px; cursor: pointer; transition: background 0.2s;
    }}
    .quick-chip:hover {{ background: #e0e7ff; border-color: #667eea; }}
    #agent-chat-input-row {{
      display: flex; padding: 10px 14px; gap: 8px;
      border-top: 1px solid #e5e7eb; background: white;
    }}
    #agent-input {{
      flex: 1; border: 1px solid #d1d5db; border-radius: 20px;
      padding: 8px 14px; font-size: 13px; outline: none;
    }}
    #agent-input:focus {{ border-color: #667eea; box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2); }}
    #agent-send {{
      background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      color: white; border: none; border-radius: 50%;
      width: 36px; height: 36px; font-size: 16px; cursor: pointer;
      display: flex; align-items: center; justify-content: center;
    }}
    #agent-send:hover {{ opacity: 0.9; }}
  `;
  parentDoc.head.appendChild(style);

  // Inject HTML
  const container = parentDoc.createElement('div');
  container.innerHTML = `
    <div id="agent-fab" title="MediStream Agent">
      🤖
      <span id="agent-badge">{_notification_count}</span>
    </div>
    <div id="agent-chat-panel">
      <div id="agent-chat-hdr">
        <span>🤖 MediStream Agent</span>
        <span id="agent-close">✕</span>
      </div>
      <div id="agent-chat-body">
        <div class="agent-msg">{_greeting}</div>
      </div>
      <div id="agent-quick-actions">
        <button class="quick-chip" data-q="summary">📊 Summary</button>
        <button class="quick-chip" data-q="which were denied?">🔴 Denied</button>
        <button class="quick-chip" data-q="top 5 highest risk?">⚠️ High Risk</button>
        <button class="quick-chip" data-q="approved claims?">✅ Approved</button>
      </div>
      <div id="agent-chat-input-row">
        <input id="agent-input" type="text" placeholder="Ask Agent...">
        <button id="agent-send">➤</button>
      </div>
    </div>
  `;
  parentDoc.body.appendChild(container);

  // Wire up events
  const fab = parentDoc.getElementById('agent-fab');
  const panel = parentDoc.getElementById('agent-chat-panel');
  const badge = parentDoc.getElementById('agent-badge');
  const closeBtn = parentDoc.getElementById('agent-close');
  const input = parentDoc.getElementById('agent-input');
  const sendBtn = parentDoc.getElementById('agent-send');
  const body = parentDoc.getElementById('agent-chat-body');

  const batchResults = {_batch_json};

  fab.addEventListener('click', (e) => {{
    e.stopPropagation();
    const isOpen = panel.style.display === 'flex';
    panel.style.display = isOpen ? 'none' : 'flex';
    if (!isOpen) badge.style.display = 'none';
  }});
  closeBtn.addEventListener('click', (e) => {{
    e.stopPropagation();
    panel.style.display = 'none';
  }});

  function addMsg(content, role) {{
    const div = parentDoc.createElement('div');
    div.className = role === 'assistant' ? 'agent-msg' : 'user-msg';
    div.textContent = content;
    body.appendChild(div);
    body.scrollTop = body.scrollHeight;
  }}

  async function ask(question) {{
    addMsg(question, 'user');
    const typing = parentDoc.createElement('div');
    typing.className = 'agent-msg'; typing.id = 'typing-ind';
    typing.textContent = '⏳ Analyzing...';
    body.appendChild(typing); body.scrollTop = body.scrollHeight;

    try {{
      const resp = await fetch('http://localhost:8000/api/claims/batch-chat', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{ question, results: batchResults }})
      }});
      const data = await resp.json();
      typing.remove();
      addMsg(data.answer || 'Sorry, I could not process that.', 'assistant');
    }} catch(e) {{
      typing.remove();
      addMsg('⚠️ Cannot connect to API.', 'assistant');
    }}

    if (panel.style.display !== 'flex') {{
      badge.style.display = 'flex';
      badge.textContent = '!';
    }}
  }}

  sendBtn.addEventListener('click', () => {{
    const t = input.value.trim();
    if (t) {{ input.value = ''; ask(t); }}
  }});
  input.addEventListener('keydown', (e) => {{
    if (e.key === 'Enter') {{ const t = input.value.trim(); if (t) {{ input.value = ''; ask(t); }} }}
  }});

  parentDoc.querySelectorAll('.quick-chip').forEach(btn => {{
    btn.addEventListener('click', () => ask(btn.dataset.q));
  }});
}})();
</script>
"""

st.components.v1.html(_injection_script, height=0)

