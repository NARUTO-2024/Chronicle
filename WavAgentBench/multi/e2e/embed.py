"""Static harness embedding helpers for WavAgentBench / multi / e2e."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

BENCH_ROOT = Path(__file__).resolve().parents[2]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import assemble_prompt, load_profile, render_backend_event

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def list_tasks() -> list[Path]:
    tasks: list[Path] = []
    for sub in sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir()):
        for t in sorted(p for p in sub.iterdir() if p.is_dir()):
            tasks.append(t)
    return tasks


def build_frontbrain_session_config(
    harness_name: str,
    *,
    active_tasks: Sequence[Mapping[str, Any]] = (),
    business_tools: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build static frontbrain system prompt + tool config for multi-task E2E."""
    profile = load_profile(harness_name)
    asm = assemble_prompt(profile, active_tasks=active_tasks, business_tools=business_tools)
    return {
        "harness_id": profile.id,
        "protocol": profile.protocol,
        "multi_task_mode": profile.multi_task_mode,
        "backend_injection_paradigm": profile.backend_injection_paradigm,
        "business_tool_placement": profile.business_tool_placement,
        "system_prompt": asm.system_prompt,
        "tools": asm.openai_tools(),
        "render_backend_event": lambda ev, idx=0: render_backend_event(ev, profile, index=idx, multi_task=True),
    }
