"""Pluggable multi-provider LLM registry for Chronicle.

Supports registering heterogeneous OpenAI-compatible backends (e.g., Qwen,
DeepSeek, Kimi, OpenAI, or self-hosted vLLM/SGLang endpoints) per role
(`user_simulator`, `front_brain`, `back_brain`, `judge`, `spec_author`)
strictly via environment variables or user-provided YAML/JSON configuration.
Zero API keys or internal endpoints are hardcoded.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore


@dataclass(frozen=True)
class ProviderSpec:
    """Declarative specification for an OpenAI-compatible model endpoint."""

    name: str
    model: str
    base_url_env: str
    api_key_env: str
    base_url: str | None = None
    api_key: str | None = None
    default_temperature: float = 0.7
    default_max_tokens: int = 2048
    timeout: float = 120.0
    extra_body: dict[str, Any] = field(default_factory=dict)

    def resolve_base_url(self) -> str:
        url = self.base_url or os.environ.get(self.base_url_env, "").strip()
        if not url:
            raise RuntimeError(
                f"Provider '{self.name}' requires base URL via env var '{self.base_url_env}' "
                f"or explicit `base_url` in provider config."
            )
        return url

    def resolve_api_key(self) -> str:
        key = self.api_key or os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"Provider '{self.name}' requires API key via env var '{self.api_key_env}' "
                f"or explicit `api_key` in provider config."
            )
        return key


def _is_openai_no_temp_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return m.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))


class OpenAICompatClient:
    """Thin wrapper around the standard `openai.OpenAI` SDK client."""

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI  # lazy import

            self._client = OpenAI(
                base_url=self.spec.resolve_base_url(),
                api_key=self.spec.resolve_api_key(),
                timeout=self.spec.timeout,
            )
        return self._client

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Any:
        is_gpt6 = _is_openai_no_temp_model(self.spec.model)
        eff_max = (
            max_completion_tokens
            if max_completion_tokens is not None
            else (self.spec.default_max_tokens if max_tokens is None else max_tokens)
        )
        # GPT-6.2 series tool calling uses the OpenAI Responses API
        if is_gpt6 and tools:
            resp_kwargs: dict[str, Any] = {
                "model": self.spec.model,
                "input": messages,
                "tools": tools,
                "max_output_tokens": eff_max,
            }
            return self._get_client().responses.create(**resp_kwargs)

        kwargs: dict[str, Any] = {
            "model": self.spec.model,
            "messages": messages,
        }
        if is_gpt6:
            kwargs["max_completion_tokens"] = eff_max
        else:
            kwargs["temperature"] = self.spec.default_temperature if temperature is None else temperature
            kwargs["max_tokens"] = eff_max
        if tools:
            kwargs["tools"] = tools
        if response_format:
            kwargs["response_format"] = response_format
        merged_extra = dict(self.spec.extra_body)
        if extra_body:
            merged_extra.update(extra_body)
        if is_gpt6:
            merged_extra.pop("enable_thinking", None)
        if merged_extra:
            kwargs["extra_body"] = merged_extra
        return self._get_client().chat.completions.create(**kwargs)


class ProviderRegistry:
    """Registry supporting heterogeneous provider pools (e.g., Qwen, DeepSeek, Kimi)."""

    def __init__(self) -> None:
        self._providers: dict[str, ProviderSpec] = {}
        self._role_pools: dict[str, list[str]] = {}
        self._custom_factories: dict[str, Callable[[ProviderSpec], Any]] = {}

    def register(self, spec: ProviderSpec) -> None:
        self._providers[spec.name] = spec

    def register_factory(self, provider_name: str, factory: Callable[[ProviderSpec], Any]) -> None:
        """Register a custom client factory for non-OpenAI-compatible backends."""
        self._custom_factories[provider_name] = factory

    def bind_role(self, role: str, provider_names: Sequence[str]) -> None:
        """Bind a logical role (e.g., 'user_simulator', 'back_brain') to one or more providers."""
        missing = [n for n in provider_names if n not in self._providers]
        if missing:
            raise KeyError(f"Unknown providers for role '{role}': {missing}")
        self._role_pools[role] = list(provider_names)

    def get_spec(self, name: str) -> ProviderSpec:
        if name not in self._providers:
            raise KeyError(f"Provider '{name}' is not registered. Available: {sorted(self._providers)}")
        return self._providers[name]

    def get_client(self, name: str) -> Any:
        spec = self.get_spec(name)
        if name in self._custom_factories:
            return self._custom_factories[name](spec)
        return OpenAICompatClient(spec)

    def sample_for_role(self, role: str, *, rng: random.Random | None = None) -> tuple[str, Any]:
        """Sample a provider from the role's heterogeneous pool (used per episode)."""
        pool = self._role_pools.get(role)
        if not pool:
            raise KeyError(f"No providers bound to role '{role}'. Registered roles: {sorted(self._role_pools)}")
        chooser = rng or random
        chosen = chooser.choice(pool)
        return chosen, self.get_client(chosen)

    def list_providers(self) -> list[str]:
        return sorted(self._providers)

    def list_role_pool(self, role: str) -> list[str]:
        return list(self._role_pools.get(role, []))

    @classmethod
    def default_env_registry(cls) -> "ProviderRegistry":
        """Build a default registry pre-wired with standard env-var slots for Qwen, DeepSeek, Kimi, and OpenAI."""
        reg = cls()
        reg.register(
            ProviderSpec(
                name="qwen",
                model=os.environ.get("CHRONICLE_QWEN_MODEL", "qwen3.8-max"),
                base_url_env="CHRONICLE_QWEN_BASE_URL",
                api_key_env="CHRONICLE_QWEN_API_KEY",
            )
        )
        reg.register(
            ProviderSpec(
                name="deepseek",
                model=os.environ.get("CHRONICLE_DEEPSEEK_MODEL", "deepseek-chat"),
                base_url_env="CHRONICLE_DEEPSEEK_BASE_URL",
                api_key_env="CHRONICLE_DEEPSEEK_API_KEY",
            )
        )
        reg.register(
            ProviderSpec(
                name="kimi",
                model=os.environ.get("CHRONICLE_KIMI_MODEL", "kimi-latest"),
                base_url_env="CHRONICLE_KIMI_BASE_URL",
                api_key_env="CHRONICLE_KIMI_API_KEY",
            )
        )
        reg.register(
            ProviderSpec(
                name="openai",
                model=os.environ.get("OPENAI_MODEL", os.environ.get("CHRONICLE_OPENAI_MODEL", "gpt-6.2-sol")),
                base_url=os.environ.get("OPENAI_BASE_URL", os.environ.get("CHRONICLE_OPENAI_BASE_URL", "https://api.openai.com/v1")),
                base_url_env="OPENAI_BASE_URL",
                api_key_env="OPENAI_API_KEY",
            )
        )
        # Bind roles to configured providers (or full heterogeneous pool when none are set yet)
        configured = [
            name
            for name, env_keys in [
                ("qwen", ("CHRONICLE_QWEN_API_KEY",)),
                ("deepseek", ("CHRONICLE_DEEPSEEK_API_KEY",)),
                ("kimi", ("CHRONICLE_KIMI_API_KEY",)),
                ("openai", ("OPENAI_API_KEY", "CHRONICLE_OPENAI_API_KEY")),
            ]
            if any(os.environ.get(k, "").strip() for k in env_keys)
        ]
        hetero_pool = configured if configured else ["qwen", "deepseek", "kimi"]
        reg.bind_role("user_simulator", hetero_pool)
        reg.bind_role("back_brain", hetero_pool)
        reg.bind_role("teacher_front_brain", hetero_pool)
        # Classifiers default to Qwen (qwen3.8-max); Turn-level & UX scoring judges default to OpenAI (gpt-6.2-sol)
        default_classifier = ["qwen"] if "qwen" in configured else ([configured[0]] if configured else ["qwen"])
        default_judge = ["openai"] if "openai" in configured else ([configured[0]] if configured else ["openai"])
        reg.bind_role("classifier", default_classifier)
        reg.bind_role("judge", default_judge)
        reg.bind_role("ux_judge", default_judge)
        reg.bind_role("spec_author", [configured[0]] if configured else ["qwen"])
        reg.bind_role("sim_backbrain_author", ["deepseek"] if "deepseek" in configured else ([configured[0]] if configured else ["deepseek"]))
        return reg

    @classmethod
    def from_file(cls, path: str | Path) -> "ProviderRegistry":
        """Load providers and role pools from a YAML or JSON config file."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            if yaml is None:
                raise ImportError("PyYAML is required to load YAML provider configs: `pip install pyyaml`")
            cfg = yaml.safe_load(text)
        else:
            cfg = json.loads(text)

        reg = cls()
        for name, item in (cfg.get("providers") or {}).items():
            reg.register(
                ProviderSpec(
                    name=name,
                    model=item["model"],
                    base_url_env=item.get("base_url_env", f"CHRONICLE_{name.upper()}_BASE_URL"),
                    api_key_env=item.get("api_key_env", f"CHRONICLE_{name.upper()}_API_KEY"),
                    base_url=item.get("base_url"),
                    api_key=item.get("api_key"),
                    default_temperature=float(item.get("default_temperature", 0.7)),
                    default_max_tokens=int(item.get("default_max_tokens", 2048)),
                    timeout=float(item.get("timeout", 120.0)),
                    extra_body=dict(item.get("extra_body") or {}),
                )
            )
        for role, pool in (cfg.get("roles") or {}).items():
            reg.bind_role(role, pool)
        return reg
