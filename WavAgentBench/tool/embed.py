"""Static embedding helpers for WavAgentBench / tool."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from harness import embed_sample_chat, embed_sample_realtime, load_profile

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"


def list_samples() -> list[Path]:
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.is_dir())


def embed_sample(
    sample_dir: str | Path,
    harness_name: str,
    *,
    wire_format: str = "chat",
) -> dict[str, Any]:
    """Statically embed one tool-use sample for any harness supporting business tools.

    - `gander` / `amphionlive`: business tools mounted on frontbrain (`tools`).
    - `realtime_venus`: business tools routed to Midbrain (`backbrain_business_tools`).
    - `gpt_live_1`: `business_tool_placement == "none"` (frontbrain tool-use N/A).
    """
    profile = load_profile(harness_name)
    if wire_format == "chat":
        return embed_sample_chat(sample_dir, profile)
    if wire_format == "realtime":
        return embed_sample_realtime(sample_dir, profile)
    raise ValueError(f"Unsupported wire_format: {wire_format!r}")
