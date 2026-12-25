#!/usr/bin/env python3
"""Blank template for evaluating any external Audio-Chat / Cascaded LLM on WavAgentBench.

Preserves full static harness embedding (`gander`, `realtime_venus`, `amphionlive`, `native`).
Fill in `ChatModelAdapter.generate()` with your own model's official API or local inference call.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ChatModelAdapter(ABC):
    """Abstract adapter for a turn-based audio-LLM or cascaded ASR->LLM model."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run one turn and return {'text': str, 'tool_calls': list[dict]}."""
        raise NotImplementedError("Implement your model's generation call here.")
