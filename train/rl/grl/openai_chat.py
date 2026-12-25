"""OpenAI-compatible chat completion client for Chronicle Stage 3 RL.

Routes requests through `providers.ProviderRegistry` or standard OpenAI-compatible
environment variables (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`).
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any

QWEN38 = os.environ.get("CHRONICLE_DEFAULT_MODEL", "gpt-4o")
QWEN_ONLY = "openai_compatible"
ROUTER_ENV = "CHRONICLE_PROVIDER_ROUTER"

_CONFIGURED_MODELS: set[str] = set()
_PROVIDER_POOL: Any = None


def configure_routing(config: dict[str, Any] | None = None, *, provider_pool: Any = None) -> None:
    """Bind provider routing configuration from RL config or ProviderRegistry."""
    global _PROVIDER_POOL
    if provider_pool is not None:
        _PROVIDER_POOL = provider_pool
    if isinstance(config, dict):
        for key in ("model", "user_simulator_model", "backbrain_model", "judge_model"):
            val = config.get(key)
            if isinstance(val, str) and val.strip():
                _CONFIGURED_MODELS.add(val.strip())
        judge_cfg = config.get("judge")
        if isinstance(judge_cfg, dict) and isinstance(judge_cfg.get("model"), str):
            _CONFIGURED_MODELS.add(judge_cfg["model"].strip())
        models_cfg = config.get("actor_models")
        if isinstance(models_cfg, dict):
            for v in models_cfg.values():
                if isinstance(v, str) and v.strip():
                    _CONFIGURED_MODELS.add(v.strip())


def active_models() -> set[str]:
    models = set(_CONFIGURED_MODELS)
    for env_key in ("OPENAI_MODEL", "CHRONICLE_DEFAULT_MODEL", "CHRONICLE_JUDGE_MODEL"):
        val = os.environ.get(env_key)
        if val:
            models.add(val.strip())
    models.add(QWEN38)
    return models


def _resolve_endpoint(model: str, role: str | None = None) -> tuple[str, str, str]:
    if _PROVIDER_POOL is not None:
        try:
            spec = _PROVIDER_POOL.sample_for_role(role or "back_brain")
            return spec.base_url.rstrip("/"), spec.api_key(), spec.model or model
        except Exception:
            pass
    base_url = (
        os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("CHRONICLE_API_BASE")
        or "https://api.openai.com/v1"
    ).rstrip("/")
    key = (
        os.environ.get("OPENAI_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("MOONSHOT_API_KEY")
        or ""
    )
    return base_url, key, model


def select_route(model: str, *, role: str | None = None) -> tuple[dict[str, Any], str]:
    base_url, _, resolved_model = _resolve_endpoint(model, role=role)
    ticket = {
        "base_url": base_url,
        "model": resolved_model,
        "role": role or "default",
        "selected_at": time.time(),
    }
    return ticket, resolved_model


def record_route(
    ticket: dict[str, Any] | None,
    role: str | None,
    model: str | None,
    *args: Any,
    **kwargs: Any,
) -> None:
    """Optional telemetry hook for route tracking (no-op in local open-source mode)."""
    return None


def chat_completion(
    model: str,
    payload: dict[str, Any],
    timeout: int | float = 120,
    *,
    role: str | None = None,
    route: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Send a standard OpenAI-compatible `/chat/completions` HTTP request."""
    base_url, key, resolved_model = _resolve_endpoint(model, role=role)
    if isinstance(route, dict) and route.get("base_url"):
        base_url = str(route["base_url"]).rstrip("/")
    body = dict(payload)
    body.setdefault("model", resolved_model)
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))
