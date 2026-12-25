"""Static embedding helpers for WavAgentBench / chat."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import (
    embed_sample_chat,
    embed_sample_gpt_live,
    embed_sample_realtime,
    load_profile,
)

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def list_samples() -> list[Path]:
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir())


def embed_sample(
    sample_dir: str | Path,
    harness_name: str,
    *,
    wire_format: str = "chat",
) -> dict[str, Any]:
    """Statically embed one chat sample for any registered harness.

    Args:
        sample_dir: Path to `chat/samples/<sample_id>`.
        harness_name: One of `gander`, `amphionlive`, `realtime_venus`, `gpt_live_1`, or a JSON path.
        wire_format: `"chat"` (OpenAI Chat Completions), `"realtime"` (Realtime WS), or `"gpt_live"` (Native Live WS).
    """
    profile = load_profile(harness_name)
    if wire_format == "chat":
        return embed_sample_chat(sample_dir, profile)
    if wire_format == "realtime":
        return embed_sample_realtime(sample_dir, profile)
    if wire_format == "gpt_live":
        return embed_sample_gpt_live(sample_dir, profile)
    raise ValueError(f"Unsupported wire_format: {wire_format!r}")
