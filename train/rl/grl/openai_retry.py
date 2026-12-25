"""Retry schedule wrapper for OpenAI-compatible chat completions in Stage 3 RL."""
from __future__ import annotations

import os
import time
from typing import Any

from .openai_chat import chat_completion

DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
ATTEMPT_TIMEOUT: int = 120


class Exhausted(RuntimeError):
    """Raised when all scheduled retry attempts for a chat request fail."""


def enabled() -> bool:
    return os.environ.get("CHRONICLE_DISABLE_HTTP_RETRY", "").lower() not in ("1", "true", "yes")


def scheduled_chat(
    model: str,
    payload: dict[str, Any],
    *,
    role: str | None = None,
    route: dict[str, Any] | None = None,
    timeout: int | float | None = None,
    delays: tuple[float, ...] | list[float] | None = None,
) -> dict[str, Any]:
    schedule = tuple(delays) if delays is not None else DELAYS
    attempt_timeout = timeout if timeout is not None else ATTEMPT_TIMEOUT
    last_err: Exception | None = None
    for idx, wait_s in enumerate((0.0, *schedule)):
        if idx > 0 and wait_s > 0:
            time.sleep(wait_s)
        try:
            return chat_completion(
                model,
                payload,
                timeout=attempt_timeout,
                role=role,
                route=route,
            )
        except Exception as exc:
            last_err = exc
    raise Exhausted(f"Chat completion failed after {len(schedule) + 1} attempts: {last_err}") from last_err
