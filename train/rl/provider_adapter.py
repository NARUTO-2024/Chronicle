"""Pluggable multi-provider actor adapter for Chronicle Stage 3 RL.

Replaces single-endpoint clients with `providers.ProviderRegistry`, enabling
heterogeneous per-episode sampling across Qwen, DeepSeek, Kimi, OpenAI, or
custom OpenAI-compatible servers for `user_simulator`, `back_brain`, and `judge`.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from providers import ProviderRegistry  # noqa: E402


class RLProviderPool:
    """Role-aware provider pool for RL rollouts (live Docker or simulated back-brain)."""

    def __init__(self, registry: ProviderRegistry | None = None, seed: int = 42) -> None:
        self.registry = registry or ProviderRegistry.default_env_registry()
        self.rng = random.Random(seed)

    @classmethod
    def from_config(cls, config_path: str | Path | None = None, seed: int = 42) -> "RLProviderPool":
        if config_path:
            return cls(ProviderRegistry.from_file(config_path), seed=seed)
        return cls(ProviderRegistry.default_env_registry(), seed=seed)

    def sample_user_simulator(self) -> tuple[str, Any]:
        return self.registry.sample_for_role("user_simulator", rng=self.rng)

    def sample_back_brain(self) -> tuple[str, Any]:
        return self.registry.sample_for_role("back_brain", rng=self.rng)

    def get_judge(self) -> tuple[str, Any]:
        return self.registry.sample_for_role("judge", rng=self.rng)
