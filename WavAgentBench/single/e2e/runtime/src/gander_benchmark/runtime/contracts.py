"""Harness-neutral component boundaries; no benchmark rule names an API function.

Frontend and harness implementations are a matched pair: a frontend discovers
the selected harness's own tool schema rather than pretending all harnesses
share Gander's functions.  The small lifecycle view below is for the benchmark
controller, not a model-facing tool schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol
import importlib


@dataclass(frozen=True)
class TaskView:
    task_id: str
    status: str
    owner_id: str = ""


@dataclass(frozen=True)
class RunView:
    run_id: str
    task_id: str
    status: str


class Frontend(Protocol):
    owner_id: str
    error: Any
    history: list

    @property
    def is_busy(self) -> bool: ...

    async def start(self) -> Any: ...
    async def send_user(self, text: str, *, turn_id: str, environment_ref: str) -> Mapping[str, Any]: ...
    async def close(self) -> None: ...


class AudioFrontend(Protocol):
    """Optional native speech interface, enabled by the speech configuration.

    The trusted transcript is for backend turn binding. The conversational
    model consumes the audio. Public reply callbacks include actual audio.
    """
    owner_id: str
    error: Any
    history: list

    @property
    def is_busy(self) -> bool: ...

    async def start(self) -> Any: ...
    async def send_audio(self, audio: Mapping[str, Any], *, turn_id: str,
                         environment_ref: str, trusted_transcript: str) -> Mapping[str, Any]: ...
    async def close(self) -> None: ...


class Harness(Protocol):
    """Native API plus factual lifecycle; ``native`` can use arbitrary tool names."""
    native: Any

    def tasks(self, owner_id: str) -> list[TaskView]: ...
    def runs(self, owner_id: str) -> list[RunView]: ...
    async def close(self) -> None: ...


class Backend(Protocol):
    """The harness owns routing to this executor; no gold task is passed here."""
    native: Any
    name: str

    async def start(self) -> None: ...
    async def close(self) -> None: ...


@dataclass
class ComponentContext:
    environment: dict
    trace: Callable
    docker: Any
    business: Any
    api_kwargs: dict
    instructions: str
    options: dict = field(default_factory=dict)


@dataclass
class FrontendContext:
    component: ComponentContext
    harness: Harness
    owner_id: str
    episode_id: str
    on_public_reply: Callable
    goal_version: Callable
    system_prompt: str


def load_factory(reference: str) -> Callable:
    """Load an explicitly configured Python factory, never evaluate source text."""
    if not isinstance(reference, str) or ":" not in reference:
        raise ValueError("Plugin factory must be module:callable")
    module, name = reference.split(":", 1)
    if not module or not name or name.startswith("_") or "." in name:
        raise ValueError("Plugin factory must name one public module attribute")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        raise TypeError("Configured plugin is not callable: " + reference)
    return factory


def require_frontend(frontend: Any) -> None:
    required = ("start", "send_user", "close", "owner_id", "error", "is_busy", "history")
    missing = [name for name in required if not hasattr(frontend, name)]
    if missing:
        raise TypeError("Frontend plugin is missing: " + ", ".join(missing))


def require_harness(harness: Any) -> None:
    required = ("native", "tasks", "runs", "close")
    if any(not hasattr(harness, name) for name in required):
        raise TypeError("Harness plugin must expose native, tasks(), runs(), close()")


class LifecycleLedger:
    """Compatibility facade used only by the preserved simulator's controller."""
    def __init__(self, harness: Harness):
        self.harness = harness

    def list_tasks(self, owner_id: str):
        return self.harness.tasks(owner_id)

    def list_runs(self, owner_id: str):
        return self.harness.runs(owner_id)

    def close(self):
        return None


class LifecycleGateway:
    def __init__(self, harness: Harness):
        self.ledger = LifecycleLedger(harness)
