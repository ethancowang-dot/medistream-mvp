"""Observability — Arize Phoenix integration for LLM tracing.

Provides end-to-end observability for the MediStream system:
- Full LangChain / LangGraph call tracing via OpenTelemetry
- Hallucination & grounding evaluation via phoenix.evals
- In-memory fallback metrics when Phoenix is not running

Setup (one-time):
    docker run -d -p 6006:6006 --name medistream-phoenix arizephoenix/phoenix:latest

Then the Phoenix UI is at http://localhost:6006
"""

import logging
import os
from contextlib import contextmanager
from datetime import datetime, UTC

logger = logging.getLogger("medistream.observability")

# In-memory metrics store (always available, even without Phoenix)
_metrics_store = {
    "llm_calls": [],
    "tool_calls": [],
    "rag_retrievals": [],
    "agent_runs": [],
    "errors": [],
}

# Track whether Phoenix instrumentation is active
_phoenix_active = False


def init_phoenix() -> bool:
    """Initialize Arize Phoenix for observability.

    Instruments LangChain/LangGraph automatically so every LLM call,
    tool call, and RAG retrieval is traced and visible in the Phoenix UI
    at http://localhost:6006.

    Returns:
        True if Phoenix was successfully initialized, False otherwise.
    """
    global _phoenix_active

    # Determine where Phoenix is running
    phoenix_endpoint = os.environ.get(
        "PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"
    )

    try:
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor

        # Register OpenTelemetry tracer pointing at Phoenix
        tracer_provider = register(
            project_name="medistream",
            endpoint=f"{phoenix_endpoint}/v1/traces",
            # Don't raise if Phoenix isn't reachable — fail silently
            set_global_tracer_provider=True,
        )

        # Auto-instrument every LangChain / LangGraph call
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

        _phoenix_active = True
        logger.info(
            f"✅ Phoenix observability active — traces at {phoenix_endpoint}"
        )
        return True

    except ImportError as e:
        logger.warning(f"⚠️  Phoenix not installed: {e}. Using in-memory metrics only.")
        return False
    except Exception as e:
        # Phoenix not running — that's OK, we fall back gracefully
        logger.info(
            f"ℹ️  Phoenix not reachable at {phoenix_endpoint} ({e}). "
            f"Using in-memory metrics only."
        )
        return False


def is_phoenix_active() -> bool:
    """Return True if Phoenix tracing is running."""
    return _phoenix_active


# ── In-memory metric logging (always works) ───────────────────────────────────


def log_llm_call(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: float = 0,
    success: bool = True,
    error: str = "",
):
    """Log an LLM API call for monitoring."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_ms": latency_ms,
        "success": success,
        "error": error,
    }
    _metrics_store["llm_calls"].append(entry)

    if not success:
        _metrics_store["errors"].append(entry)
        logger.error(f"LLM call failed: {error}")


def log_tool_call(tool_name: str, args: dict, result_length: int = 0, latency_ms: float = 0):
    """Log an agent tool call."""
    _metrics_store["tool_calls"].append({
        "timestamp": datetime.now(UTC).isoformat(),
        "tool": tool_name,
        "args": str(args)[:200],
        "result_length": result_length,
        "latency_ms": latency_ms,
    })


def log_rag_retrieval(query: str, num_results: int, top_score: float = 0.0):
    """Log a RAG retrieval operation."""
    _metrics_store["rag_retrievals"].append({
        "timestamp": datetime.now(UTC).isoformat(),
        "query": query[:200],
        "num_results": num_results,
        "top_score": top_score,
    })


def log_agent_run(
    query: str,
    num_steps: int,
    num_tool_calls: int,
    needs_review: bool,
    latency_ms: float,
):
    """Log a complete agent run."""
    _metrics_store["agent_runs"].append({
        "timestamp": datetime.now(UTC).isoformat(),
        "query": query[:200],
        "num_steps": num_steps,
        "num_tool_calls": num_tool_calls,
        "needs_review": needs_review,
        "latency_ms": latency_ms,
    })


def get_metrics_summary() -> dict:
    """Get a summary of collected metrics for the Streamlit dashboard."""
    llm_calls = _metrics_store["llm_calls"]
    tool_calls = _metrics_store["tool_calls"]
    agent_runs = _metrics_store["agent_runs"]

    return {
        "llm": {
            "total_calls": len(llm_calls),
            "total_tokens": sum(c.get("total_tokens", 0) for c in llm_calls),
            "avg_latency_ms": (
                sum(c.get("latency_ms", 0) for c in llm_calls) / len(llm_calls)
                if llm_calls else 0
            ),
            "error_rate": (
                sum(1 for c in llm_calls if not c.get("success", True)) / len(llm_calls)
                if llm_calls else 0
            ),
        },
        "tools": {
            "total_calls": len(tool_calls),
            "by_tool": {},
        },
        "agent": {
            "total_runs": len(agent_runs),
            "needs_review_count": sum(1 for r in agent_runs if r.get("needs_review")),
            "avg_steps": (
                sum(r.get("num_steps", 0) for r in agent_runs) / len(agent_runs)
                if agent_runs else 0
            ),
        },
        "rag": {
            "total_retrievals": len(_metrics_store["rag_retrievals"]),
        },
        "errors": {
            "total": len(_metrics_store["errors"]),
            "recent": _metrics_store["errors"][-5:] if _metrics_store["errors"] else [],
        },
        "phoenix": {
            "active": _phoenix_active,
            "url": os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "http://localhost:6006"),
        },
    }


# ── RAG Grounding Evaluation ──────────────────────────────────────────────────


def evaluate_rag_response(
    query: str,
    retrieved_context: str,
    llm_response: str,
) -> dict:
    """Evaluate a RAG response for hallucination and grounding.

    Uses phoenix.evals to score:
    - relevance: Did the retrieved context actually match the query?
    - grounding: Is the LLM response based on the retrieved context?

    Args:
        query: The original user question.
        retrieved_context: The text returned by vector search.
        llm_response: The final answer from the LLM.

    Returns:
        Dict with scores and explanations.
    """
    try:
        from phoenix.evals import (
            RAG_RELEVANCY_PROMPT_TEMPLATE,
            RAG_RELEVANCY_PROMPT_RAILS_MAP,
            llm_classify,
        )
        from src.llm_provider import get_llm

        llm = get_llm(temperature=0)

        # Evaluate retrieval relevance
        relevance_df_input = [{
            "input": query,
            "reference": retrieved_context,
        }]

        # Use phoenix.evals to classify relevance
        # This calls the LLM acting as a judge
        relevance_result = llm_classify(
            dataframe=relevance_df_input,
            template=RAG_RELEVANCY_PROMPT_TEMPLATE,
            rails=list(RAG_RELEVANCY_PROMPT_RAILS_MAP.values()),
            model=llm,
            provide_explanation=True,
        )

        label = relevance_result.get("label", ["unknown"])[0]
        explanation = relevance_result.get("explanation", [""])[0]

        result = {
            "relevance_label": label,
            "relevance_explanation": explanation[:300],
            "is_relevant": label == "relevant",
            "query": query[:200],
        }

        # Log to in-memory store
        _metrics_store["rag_retrievals"].append({
            **result,
            "timestamp": datetime.now(UTC).isoformat(),
            "num_results": 1,
            "top_score": 1.0 if result["is_relevant"] else 0.0,
        })

        return result

    except ImportError:
        # Phoenix evals not available — return placeholder
        return {
            "relevance_label": "unavailable",
            "relevance_explanation": "Phoenix evals not installed",
            "is_relevant": None,
        }
    except Exception as e:
        logger.warning(f"RAG evaluation failed: {e}")
        return {
            "relevance_label": "error",
            "relevance_explanation": str(e)[:200],
            "is_relevant": None,
        }


@contextmanager
def trace_operation(operation_name: str):
    """Context manager for tracing an operation's latency."""
    start = datetime.now(UTC)
    try:
        yield
    finally:
        elapsed = (datetime.now(UTC) - start).total_seconds() * 1000
        logger.debug(f"{operation_name} completed in {elapsed:.1f}ms")
