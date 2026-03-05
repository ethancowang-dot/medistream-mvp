"""Retry logic with exponential backoff for LLM calls.

Implements fault-tolerant system design:
- Exponential backoff with jitter
- Auto-retry on malformed LLM output
- Configurable retry strategies
- Structured error logging

Demonstrates JD requirement:
"Design fault-tolerant systems with observability, retries, and human-in-the-loop fallbacks."
"""

import asyncio
import functools
import json
import logging
import random
import time
from typing import Callable

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
    before_sleep_log,
)

logger = logging.getLogger("medistream.retry")


class LLMFormatError(Exception):
    """Raised when LLM output doesn't match expected format."""
    pass


class LLMRateLimitError(Exception):
    """Raised when LLM API rate limit is hit."""
    pass


class ToolExecutionError(Exception):
    """Raised when a tool fails to execute."""
    pass


def retry_on_failure(
    max_retries: int = 3,
    retry_on_format_error: bool = True,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
):
    """Decorator for fault-tolerant function execution.

    Retries on transient failures with exponential backoff and jitter.

    Args:
        max_retries: Maximum number of retry attempts.
        retry_on_format_error: Whether to retry on LLM format errors.
        base_delay: Base delay in seconds.
        max_delay: Maximum delay in seconds.

    Returns:
        Decorated function with retry logic.
    """

    def decorator(func: Callable):
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            last_error = None

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except LLMFormatError as e:
                    if not retry_on_format_error or attempt == max_retries:
                        raise
                    last_error = e
                    delay = min(base_delay * (2**attempt) + random.uniform(0, 1), max_delay)
                    logger.warning(
                        f"LLM format error (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
                except (ConnectionError, TimeoutError) as e:
                    if attempt == max_retries:
                        raise
                    last_error = e
                    delay = min(base_delay * (2**attempt) + random.uniform(0, 1), max_delay)
                    logger.warning(
                        f"Connection error (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
                except Exception as e:
                    # Don't retry on unexpected errors
                    logger.error(f"Unexpected error in {func.__name__}: {e}")
                    raise

            raise last_error or RuntimeError(f"Max retries ({max_retries}) exceeded")

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            last_error = None

            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except LLMFormatError as e:
                    if not retry_on_format_error or attempt == max_retries:
                        raise
                    last_error = e
                    delay = min(base_delay * (2**attempt) + random.uniform(0, 1), max_delay)
                    logger.warning(
                        f"LLM format error (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                except (ConnectionError, TimeoutError) as e:
                    if attempt == max_retries:
                        raise
                    last_error = e
                    delay = min(base_delay * (2**attempt) + random.uniform(0, 1), max_delay)
                    logger.warning(
                        f"Connection error (attempt {attempt + 1}/{max_retries + 1}): {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                except Exception:
                    raise

            raise last_error or RuntimeError(f"Max retries ({max_retries}) exceeded")

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


# Tenacity-based retry for specific functions
llm_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential_jitter(initial=1, max=30, jitter=2),
    retry=retry_if_exception_type((ConnectionError, TimeoutError, LLMRateLimitError)),
    before_sleep=before_sleep_log(logger, logging.WARNING),
)


def validate_json_output(text: str) -> dict:
    """Validate and parse JSON from LLM output.

    Args:
        text: LLM output text that should contain JSON.

    Returns:
        Parsed JSON dict.

    Raises:
        LLMFormatError: If output is not valid JSON.
    """
    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from markdown code blocks
    import re

    json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try to find JSON-like content
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = text.find(start_char)
        end = text.rfind(end_char)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise LLMFormatError(f"Could not parse JSON from LLM output: {text[:200]}...")
