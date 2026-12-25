"""Explicit operator-owned model endpoints and environment-only credentials."""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit


def package_root():
    """Find the editable source release independently of the working directory."""
    explicit = os.environ.get("GANDER_BENCHMARK_ROOT")
    return Path(explicit).expanduser().resolve() if explicit else Path(__file__).resolve().parents[2]


def validate_endpoint(value, *, label="model endpoint"):
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("Configure " + label + " explicitly; no hosted endpoint is selected by default")
    value = value.strip()
    parsed = urlsplit(value)
    try:
        parsed.port
    except ValueError:
        raise ValueError(label + " has an invalid port") from None
    host = parsed.hostname
    if (not host or parsed.username or parsed.password or parsed.query or parsed.fragment
            or any(character.isspace() for character in value)):
        raise ValueError(label + " must be an absolute URL without credentials, query parameters, or fragments")
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(label + " must use HTTP or HTTPS")
    return value.rstrip("/")


def responses_url(value=None):
    endpoint = value or os.environ.get("GANDER_RESPONSES_URL") or os.environ.get("QWEN_RESPONSES_URL")
    endpoint = validate_endpoint(endpoint, label="responses_url or GANDER_RESPONSES_URL")
    if not urlsplit(endpoint).path.rstrip("/").endswith("/responses"):
        raise ValueError("Responses endpoint must include its /responses path")
    return endpoint


def qwen_http_url(value=None):
    return validate_endpoint(value or os.environ.get("QWEN_BASE_HTTP_API_URL"),
                             label="qwen_base_http_api_url or QWEN_BASE_HTTP_API_URL")


def api_key(env_name="QWEN_API_KEY"):
    if not isinstance(env_name, str) or not env_name or not env_name.replace("_", "A").isalnum():
        raise ValueError("api_key_env must name an environment variable")
    value = os.environ.get(env_name)
    if not value and env_name == "QWEN_API_KEY":
        value = os.environ.get("DASHSCOPE_API_KEY")
    if not value:
        raise RuntimeError("Missing model credential: set environment variable " + env_name)
    return value


def reject_inline_credentials(value):
    """Operator configuration is saved as evidence, so secret values cannot live there."""
    forbidden = {"api_key", "api_token", "access_token", "secret_key", "client_secret",
                 "password", "authorization", "bearer_token"}
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in forbidden and child:
                raise ValueError("Inline credentials are unsupported; configure api_key_env and set the environment variable")
            reject_inline_credentials(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            reject_inline_credentials(child)
