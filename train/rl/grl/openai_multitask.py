"""Open-source multi-task actor model installer for Chronicle Stage 3 RL."""
from __future__ import annotations

import os
from typing import Any


def install(config: dict[str, Any], models: dict[str, str]) -> None:
    """Propagate multi-task actor model selections into runtime environment variables."""
    if models.get("user_simulator"):
        os.environ["CHRONICLE_USERSIM_MODEL"] = str(models["user_simulator"])
    if models.get("backbrain"):
        os.environ["CHRONICLE_BACKBRAIN_MODEL"] = str(models["backbrain"])
    if models.get("judge"):
        os.environ["CHRONICLE_JUDGE_MODEL"] = str(models["judge"])
