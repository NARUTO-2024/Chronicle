#!/usr/bin/env python3
"""Blank template for evaluating any external Realtime Speech Model on WavAgentBench.

Preserves full static harness embedding (`gander`, `realtime_venus`, `amphionlive`, `native`).
Fill in `RealtimeModelAdapter.send_audio_turn()` with your own model's official SDK call.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class RealtimeModelAdapter(ABC):
    """Abstract adapter for a realtime speech-to-speech model."""

    @abstractmethod
    def connect(self, system_prompt: str, tools: list[dict[str, Any]]) -> None:
        """Initialize a realtime session with the static harness system prompt and tool schemas."""
        raise NotImplementedError("Implement your model's session initialization here.")

    @abstractmethod
    def send_audio_turn(self, wav_path: str) -> dict[str, Any]:
        """Stream a user audio turn and return {'text': str, 'tool_calls': list[dict], 'audio_out': bytes | None}."""
        raise NotImplementedError("Implement your model's audio turn call here.")

    @abstractmethod
    def send_tool_result(self, tool_call_id: str, result: str) -> dict[str, Any]:
        """Deliver a local tool or back-brain relay result back to the model."""
        raise NotImplementedError("Implement your model's tool-result delivery here.")

    def close(self) -> None:
        """Close the realtime session cleanly."""
        return None
