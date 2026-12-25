"""Open-source actor & judge model bindings for Chronicle Stage 3 RL."""
from __future__ import annotations

import os
from typing import Any

from .openai_chat import QWEN38, chat_completion

PROVIDER = "openai_compatible"
QWEN_MODEL = os.environ.get("CHRONICLE_JUDGE_MODEL", QWEN38)
WIRE_MODEL = QWEN_MODEL


def api_key() -> str:
    key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("MOONSHOT_API_KEY")
        or ""
    )
    if not key:
        raise RuntimeError(
            "No LLM API key found. Export OPENAI_API_KEY (or configure providers/config.yaml)."
        )
    return key


def task_models(seed: int | str = 42, sample_id: str = "") -> dict[str, str]:
    default_model = os.environ.get("OPENAI_MODEL", QWEN38)
    return {
        "user_simulator": os.environ.get("CHRONICLE_USERSIM_MODEL", default_model),
        "backbrain": os.environ.get("CHRONICLE_BACKBRAIN_MODEL", default_model),
        "judge": os.environ.get("CHRONICLE_JUDGE_MODEL", QWEN_MODEL),
    }


def episode_models(config: dict[str, Any], task: dict[str, Any] | None = None) -> dict[str, str]:
    if isinstance(config.get("actor_models"), dict):
        return dict(config["actor_models"])
    sid = str((task or {}).get("sample_id") or "")
    return task_models(config.get("seed", 42), sid)


def relay_kwargs(role: str) -> dict[str, Any]:
    return {
        "api_key": os.environ.get("OPENAI_API_KEY", ""),
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "role": role,
    }


def install_actor_routes(retry_module: Any, models: dict[str, str]) -> None:
    if hasattr(retry_module, "set_default_models"):
        retry_module.set_default_models(models)


def bind_codex_models(models: dict[str, str]) -> None:
    if models.get("backbrain"):
        os.environ["CHRONICLE_BACKBRAIN_MODEL"] = str(models["backbrain"])
    if models.get("user_simulator"):
        os.environ["CHRONICLE_USERSIM_MODEL"] = str(models["user_simulator"])


class OpenAICompatibleJudge:
    """Minimal judge wrapper backed by OpenAI-compatible `/chat/completions`."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.model = str(config.get("model") or QWEN_MODEL)

    def __call__(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        payload = {"model": self.model, "messages": messages, **kwargs}
        return chat_completion(self.model, payload, role="judge")


def fixed_judge(config: dict[str, Any]) -> OpenAICompatibleJudge:
    return OpenAICompatibleJudge(config)
