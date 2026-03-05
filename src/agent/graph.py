"""LangGraph Agent — Agentic workflow with reasoning loop.

Implements the core agentic workflow:
START → analyze_request → route_decision
  ├── query_structured_data (SQL via GraphQL)
  ├── search_guidelines (RAG vector search)
  ├── extract_entities (BioBERT NER)
  └── check_eligibility (rule-based + LLM reasoning)
→ synthesize_answer → human_review (if high-risk) → END

This demonstrates:
- Function calling & tool orchestration
- Reasoning loops with state management
- Human-in-the-loop fallbacks
"""

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tools import AGENT_TOOLS
from src.core.retry import retry_on_failure
from src.llm_provider import get_llm_with_tools


def _extract_text(content) -> str:
    """Extract plain text from an AIMessage content field.

    OpenAI returns content as a plain str.
    Gemini (via langchain-google-genai v4) returns content as list[dict].
    This helper normalises both into a plain string.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


# ── Agent State ─────────────────────────────────────────────────────────────


class AgentState(TypedDict):
    """State maintained throughout the agent's reasoning loop."""

    messages: Annotated[list[BaseMessage], add_messages]
    patient_id: str | None
    needs_human_review: bool
    review_reason: str
    tool_calls_count: int
    final_answer: str


# ── Agent Graph ─────────────────────────────────────────────────────────────


def create_agent_graph():
    """Create the LangGraph agent with reasoning loop.

    Returns:
        Compiled LangGraph state machine.
    """
    llm = get_llm_with_tools(AGENT_TOOLS, temperature=0.1)
    tool_node = ToolNode(AGENT_TOOLS)

    # ── Node Functions ──────────────────────────────────────────────

    def agent_node(state: AgentState) -> dict:
        """Main agent reasoning node — decides what to do next."""
        messages = state["messages"]

        # Add system prompt if not present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        response = llm.invoke(messages)

        # Track tool calls
        tool_calls_count = state.get("tool_calls_count", 0)
        if response.tool_calls:
            tool_calls_count += len(response.tool_calls)

        return {
            "messages": [response],
            "tool_calls_count": tool_calls_count,
        }

    def should_continue(state: AgentState) -> str:
        """Route: continue calling tools, go to human review, or finish."""
        messages = state["messages"]
        last_message = messages[-1]

        # Safety: limit tool calls to prevent infinite loops
        if state.get("tool_calls_count", 0) > 10:
            return "synthesize"

        # If the LLM wants to call tools, continue
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"

        # Check if the response mentions human review
        if isinstance(last_message, AIMessage):
            content = _extract_text(last_message.content).lower()
            if any(
                phrase in content
                for phrase in ["needs review", "human review", "manual review", "needs_review"]
            ):
                return "human_review"

        return "synthesize"

    def synthesize_node(state: AgentState) -> dict:
        """Synthesize the final answer from the agent's reasoning."""
        messages = state["messages"]
        last_message = messages[-1]

        final_answer = ""
        if isinstance(last_message, AIMessage):
            final_answer = _extract_text(last_message.content)

        return {"final_answer": final_answer}

    def human_review_node(state: AgentState) -> dict:
        """Flag for human-in-the-loop review."""
        from src.core.human_in_the_loop import flag_for_review

        messages = state["messages"]
        last_message = messages[-1]

        review_reason = "Agent flagged this case for human review"
        if isinstance(last_message, AIMessage):
            review_reason = _extract_text(last_message.content)[:500]

        # Queue for human review
        flag_for_review(
            case_type="agent_decision",
            description=review_reason,
            patient_id=state.get("patient_id"),
            agent_messages=[
                {"role": "assistant", "content": _extract_text(m.content)}
                for m in messages
                if isinstance(m, AIMessage)
            ],
        )

        return {
            "needs_human_review": True,
            "review_reason": review_reason,
            "final_answer": f"⚠️ This case has been flagged for human review.\n\nReason: {review_reason}\n\nA human reviewer will assess this case. You will be notified once a decision is made.",
        }

    # ── Build Graph ─────────────────────────────────────────────────

    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("synthesize", synthesize_node)
    graph.add_node("human_review", human_review_node)

    # Set entry point
    graph.set_entry_point("agent")

    # Add conditional edges
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "synthesize": "synthesize",
            "human_review": "human_review",
        },
    )

    # After tools, go back to agent for reasoning
    graph.add_edge("tools", "agent")

    # Terminal nodes
    graph.add_edge("synthesize", END)
    graph.add_edge("human_review", END)

    return graph.compile()


# Singleton agent instance
_agent = None


def get_agent():
    """Get or create the agent singleton."""
    global _agent
    if _agent is None:
        _agent = create_agent_graph()
    return _agent


@retry_on_failure(max_retries=3, retry_on_format_error=True)
async def run_agent(message: str, patient_id: str | None = None) -> dict:
    """Run the MediStream agent with a user message.

    Args:
        message: User's input message/query.
        patient_id: Optional patient ID for context.

    Returns:
        Dict with answer, reasoning steps, and metadata.
    """
    agent = get_agent()

    initial_state = AgentState(
        messages=[HumanMessage(content=message)],
        patient_id=patient_id,
        needs_human_review=False,
        review_reason="",
        tool_calls_count=0,
        final_answer="",
    )

    # Run the agent graph
    result = await agent.ainvoke(initial_state)

    # Extract reasoning steps
    steps = []
    for msg in result["messages"]:
        if isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    steps.append(
                        {
                            "type": "tool_call",
                            "tool": tc["name"],
                            "args": tc["args"],
                        }
                    )
            elif msg.content:
                steps.append({"type": "reasoning", "content": _extract_text(msg.content)[:500]})

    return {
        "answer": result.get("final_answer", ""),
        "needs_human_review": result.get("needs_human_review", False),
        "review_reason": result.get("review_reason", ""),
        "steps": steps,
        "tool_calls_count": result.get("tool_calls_count", 0),
    }
