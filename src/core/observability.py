"""Observability — Arize Phoenix integration for LLM tracing.

Provides end-to-end observability for the MediStream system:
- LLM call tracing (latency, tokens, cost)
- Tool usage tracking
- RAG retrieval quality monitoring
- Agent reasoning step logging

Demonstrates JD requirement:
"Design fault-tolerant systems with observability, retries, and human-in-the-loop fallbacks."
"""

import logging
import os
from contextlib import contextmanager
from datetime import datetime, UTC

logger = logging.getLogger("medistream.observability")

# In-memory metrics store (for when Phoenix is not available)
_metrics_store = {
    "llm_calls": [],
    "tool_calls": [],
    "rag_retrievals": [],
    "agent_runs": [],
    "errors": [],
}


def init_phoenix():
    """Initialize Arize Phoenix for observability.

    Phoenix provides a local UI for viewing traces at http://localhost:6006
    """
    try:
        import phoenix as px
        from openinference.instrumentation.langchain import LangChainInstrumentor

        # Launch Phoenix (if not already running via Docker)
        if os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"):
            logger.info("Using external Phoenix instance")
        else:
            try:
                px.launch_app()
                logger.info("🔭 Phoenix observability UI launched at http://localhost:6006")
            except Exception:
                logger.info("Phoenix already running or using Docker instance")

        # Instrument LangChain
        LangChainInstrumentor().instrument()
        logger.info("✅ LangChain instrumented for Phoenix tracing")

        return True
    except ImportError:
        logger.warning("⚠️  Phoenix not installed. Using in-memory metrics only.")
        return False
    except Exception as e:
        logger.warning(f"⚠️  Phoenix initialization failed: {e}. Using in-memory metrics.")
        return False


def log_llm_call(
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: float = 0,
    success: bool = True,
    error: str = "",
):
    """Log an LLM API call for monitoring.

    Args:
        model: Model name used.
        prompt_tokens: Number of prompt tokens.
        completion_tokens: Number of completion tokens.
        latency_ms: Call latency in milliseconds.
        success: Whether the call succeeded.
        error: Error message if failed.
    """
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
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "tool": tool_name,
        "args": str(args)[:200],
        "result_length": result_length,
        "latency_ms": latency_ms,
    }
    _metrics_store["tool_calls"].append(entry)


def log_rag_retrieval(query: str, num_results: int, top_score: float = 0.0):
    """Log a RAG retrieval operation."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "query": query[:200],
        "num_results": num_results,
        "top_score": top_score,
    }
    _metrics_store["rag_retrievals"].append(entry)


def log_agent_run(
    query: str,
    num_steps: int,
    num_tool_calls: int,
    needs_review: bool,
    latency_ms: float,
):
    """Log a complete agent run."""
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "query": query[:200],
        "num_steps": num_steps,
        "num_tool_calls": num_tool_calls,
        "needs_review": needs_review,
        "latency_ms": latency_ms,
    }
    _metrics_store["agent_runs"].append(entry)


def get_metrics_summary() -> dict:
    """Get a summary of collected metrics.

    Returns:
        Dict with aggregated metrics for the dashboard.
    """
    llm_calls = _metrics_store["llm_calls"]
    tool_calls = _metrics_store["tool_calls"]
    agent_runs = _metrics_store["agent_runs"]

    return {
        "llm": {
            "total_calls": len(llm_calls),
            "total_tokens": sum(c.get("total_tokens", 0) for c in llm_calls),
            "avg_latency_ms": (
                sum(c.get("latency_ms", 0) for c in llm_calls) / len(llm_calls)
                if llm_calls
                else 0
            ),
            "error_rate": (
                sum(1 for c in llm_calls if not c.get("success", True)) / len(llm_calls)
                if llm_calls
                else 0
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
                if agent_runs
                else 0
            ),
        },
        "rag": {
            "total_retrievals": len(_metrics_store["rag_retrievals"]),
        },
        "errors": {
            "total": len(_metrics_store["errors"]),
            "recent": _metrics_store["errors"][-5:] if _metrics_store["errors"] else [],
        },
    }


@contextmanager
def trace_operation(operation_name: str):
    """Context manager for tracing an operation's latency.

    Usage:
        with trace_operation("rag_retrieval"):
            results = vector_store.similarity_search(query)
    """
    start = datetime.now(UTC)
    try:
        yield
    finally:
        elapsed = (datetime.now(UTC) - start).total_seconds() * 1000
        logger.debug(f"{operation_name} completed in {elapsed:.1f}ms")
