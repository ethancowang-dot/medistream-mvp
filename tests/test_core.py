"""Tests for core infrastructure: retry, HITL, observability."""

import pytest
import json

from src.core.retry import validate_json_output, LLMFormatError
from src.core.human_in_the_loop import (
    flag_for_review,
    get_pending_reviews,
    process_review,
    get_review_stats,
    _review_queue,
    _review_history,
)
from src.core.observability import log_llm_call, get_metrics_summary, _metrics_store


class TestRetryLogic:
    """Test retry and JSON validation."""

    def test_validate_valid_json(self):
        result = validate_json_output('{"key": "value"}')
        assert result == {"key": "value"}

    def test_validate_json_in_code_block(self):
        result = validate_json_output('```json\n{"key": "value"}\n```')
        assert result == {"key": "value"}

    def test_validate_json_with_surrounding_text(self):
        result = validate_json_output('Here is the result: {"key": "value"} hope that helps')
        assert result == {"key": "value"}

    def test_validate_invalid_json(self):
        with pytest.raises(LLMFormatError):
            validate_json_output("this is not json at all")


class TestHumanInTheLoop:
    """Test HITL approval queue."""

    def setup_method(self):
        _review_queue.clear()
        _review_history.clear()

    def test_flag_for_review(self):
        review_id = flag_for_review(
            case_type="claim_review",
            description="High-value claim needs review",
            patient_id="test-patient-1",
            priority="high",
        )
        assert review_id is not None
        assert len(_review_queue) == 1
        assert _review_queue[0]["status"] == "pending"

    def test_get_pending_reviews(self):
        flag_for_review("test", "description 1", priority="low")
        flag_for_review("test", "description 2", priority="urgent")

        pending = get_pending_reviews()
        assert len(pending) == 2
        # Urgent should come first
        assert pending[0]["priority"] == "urgent"

    def test_process_review_approve(self):
        review_id = flag_for_review("test", "test case")
        result = process_review(review_id, approved=True, notes="Looks good")

        assert result["status"] == "approved"
        assert result["reviewer_notes"] == "Looks good"
        assert len(_review_history) == 1

    def test_process_review_deny(self):
        review_id = flag_for_review("test", "test case")
        result = process_review(review_id, approved=False, notes="Insufficient evidence")

        assert result["status"] == "denied"

    def test_review_stats(self):
        flag_for_review("test", "case 1")
        flag_for_review("test", "case 2", priority="urgent")
        review_id = flag_for_review("test", "case 3")
        process_review(review_id, approved=True)

        stats = get_review_stats()
        assert stats["pending_count"] == 2
        assert stats["approved_count"] == 1
        assert stats["urgent_pending"] == 1


class TestObservability:
    """Test observability metrics."""

    def setup_method(self):
        for key in _metrics_store:
            _metrics_store[key].clear()

    def test_log_llm_call(self):
        log_llm_call(
            model="gpt-4o-mini",
            prompt_tokens=100,
            completion_tokens=50,
            latency_ms=250,
        )
        summary = get_metrics_summary()
        assert summary["llm"]["total_calls"] == 1
        assert summary["llm"]["total_tokens"] == 150

    def test_error_tracking(self):
        log_llm_call(model="test", success=False, error="Rate limit")

        summary = get_metrics_summary()
        assert summary["errors"]["total"] == 1
        assert summary["llm"]["error_rate"] == 1.0
