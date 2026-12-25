"""Bounded Qwen recovery before any response/tool bytes reach Codex.

Installed only in a new episode process. Frozen vendor sources are unchanged.
The existing RL fallback bridge preserves history, tools and output constraints.
"""
from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time

VERSION = "e2e-local-technical-recovery-v1"
WORKSPACE = Path("/cpfs_intern/users/user.lyz")
MAX_BYTES = 64 * 1024 * 1024


class TechnicalRetryExhausted(RuntimeError):
    reason_code = "LOCAL_TECHNICAL_RETRIES_EXHAUSTED"
    def __init__(self, phase):
        self.phase = phase
        super().__init__(f"{self.reason_code}: {phase}")


class InvalidUpstreamResponse(RuntimeError):
    def __init__(self, code, status=None):
        self.reason_code, self.http_status = code, status
        super().__init__(code)


def settings(config=None):
    options = dict((config or {}).get("technical_retry", {}))
    result = {"enabled": True, "primary_attempts": 3, "fallback_attempts": 1,
              "backoff_seconds": 20., "backoff_max_seconds": 60.,
              "attempt_timeout_seconds": 300.,
              "fallback_credential_script": str(WORKSPACE / "scripts/qwen.py"),
              "fallback_rl_root": str(WORKSPACE / "Omni-Interaction-Agent/gander_frontbrain_rl"),
              **options}
    if type(result["enabled"]) is not bool:
        raise ValueError("technical_retry.enabled must be boolean")
    if result["primary_attempts"] != 3 or result["fallback_attempts"] != 1:
        raise ValueError("This protocol requires three primary attempts plus one fallback")
    for key in ("backoff_seconds", "backoff_max_seconds", "attempt_timeout_seconds"):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid retry duration: " + key)
    if not 0 < result["attempt_timeout_seconds"] <= 300:
        raise ValueError("Individual requests must finish within 300 seconds")
    if not result["backoff_seconds"] <= result["backoff_max_seconds"] <= 60:
        raise ValueError("Backoff must be bounded by 60 seconds")
    return result


def transport_budget(options):
    # Includes all four requests and both primary backoffs. The extra margin is
    # for local proxy/turn settlement, not an additional model attempt.
    return 4 * options["attempt_timeout_seconds"] + sum(
        min(options["backoff_max_seconds"], options["backoff_seconds"] * 2 ** n)
        for n in range(2)) + 60


def backend_failure_reason(bundle):
    """Service exhaustion is infrastructure failure, not a failed model task."""
    relay = getattr(bundle, "relay", None)
    if getattr(relay, "_technical_exhaustions", 0):
        return "backend_qwen_local_retries_exhausted"
    if getattr(relay, "_technical_delivery_failures", 0):
        return "backend_qwen_response_delivery_failed"
    return None


def fallback_module(options):
    root = Path(options["fallback_rl_root"]).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("grl.qwen_fallback")
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ValueError("Unexpected Qwen fallback module source")
    return module


def validate_fallback(options):
    module = fallback_module(options)
    # Parse literals only; never execute the credential example or serialize it.
    module.load_settings(options["fallback_credential_script"])
    bridge = importlib.import_module("grl.qwen_context_bridge")
    return {str(Path(m.__file__).resolve()): hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (module, bridge)}


async def fallback_response(body, options, identity, audit_path):
    module = fallback_module(options)
    scope = module.Scope({"enabled": True, "mode": "one_request",
                          "credential_script": options["fallback_credential_script"],
                          "timeout": options["attempt_timeout_seconds"]}, identity, audit_path)
    # Calling the bridge directly does exactly ONE compatible-endpoint request.
    # No global install_scope or hidden SDK retry is involved.
    return await asyncio.to_thread(module.responses_fallback, scope, body)


def validate_response(payload, content_type, *, stream):
    """A 200 header is not completion. Reject broken SSE before tool dispatch."""
    if len(payload) > MAX_BYTES:
        raise InvalidUpstreamResponse("upstream_response_too_large")
    try:
        if stream or "text/event-stream" in content_type:
            terminal = []
            # Standard SSE permits multiline data fields and CRLF framing.
            for frame in payload.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
                data = "\n".join(line[5:].lstrip() for line in frame.splitlines() if line.startswith("data:"))
                if not data or data == "[DONE]":
                    continue
                event = json.loads(data)
                if event.get("type") in {"error", "response.failed", "response.incomplete"} or event.get("error"):
                    raise InvalidUpstreamResponse("upstream_stream_failed")
                if event.get("type") == "response.completed":
                    terminal.append(event.get("response"))
            if len(terminal) != 1:
                raise InvalidUpstreamResponse("missing_or_duplicate_response_completed")
            response = terminal[0]
        else:
            response = json.loads(payload)
        if not isinstance(response, dict) or response.get("status") != "completed" or response.get("error"):
            raise InvalidUpstreamResponse("upstream_response_not_completed")
        output = response.get("output")
        if not isinstance(output, list) or not output:
            raise InvalidUpstreamResponse("upstream_empty_response")
        # Invalid model tool arguments are still model outputs, not a reason to
        # resample for a better task result. Only transport structure is checked.
    except (UnicodeError, ValueError, TypeError, AttributeError) as error:
        raise InvalidUpstreamResponse("upstream_invalid_response_encoding") from error


@asynccontextmanager
async def request_permit(relay):
    """Preserve the deployed per-node limiter while bypassing nested retries."""
    wrapper = relay._client
    gate = getattr(wrapper, "gate", None)
    if gate is not None and hasattr(wrapper, "client"):
        async with gate.async_permit(wrapper.role):
            yield wrapper.client
    else:
        yield wrapper


async def primary_response(relay, encoded, options):
    async with request_permit(relay) as client:
        # send() avoids the old global stream() retry hook. Node permits above
        # are still held for exactly this physical request and released on exit.
        request = client.build_request("POST", relay.upstream_url, content=encoded,
            headers={"Authorization": "Bearer " + relay._api_key,
                     "Content-Type": "application/json", "Accept": "text/event-stream, application/json"},
            timeout=options["attempt_timeout_seconds"])
        response = await client.send(request, stream=True)
        try:
            if response.status_code != 200:
                raise InvalidUpstreamResponse("upstream_http_error", response.status_code)
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise InvalidUpstreamResponse("upstream_response_too_large")
                chunks.append(chunk)
            return response.headers.get("content-type", "application/json"), b"".join(chunks)
        finally:
            await response.aclose()


async def complete_request(relay, ident, encoded, options, *, primary=primary_response, fallback=fallback_response):
    """Retry only inference. Neither branch can execute Docker/business tools."""
    body = json.loads(encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    failed = getattr(relay, "_technical_failed_bodies", set())
    relay._technical_failed_bodies = failed
    if digest in failed:
        relay._audit("exhausted_request_replay_blocked", request_id=ident, sha256=digest)
        raise TechnicalRetryExhausted("responses")
    force_fallback = getattr(relay, "_technical_route", "primary") == "fallback"
    routes = ["fallback"] if force_fallback else ["primary"] * 3 + ["fallback"]
    for index, route in enumerate(routes, 1):
        if hasattr(relay, "_rate_lock"):
            async with relay._rate_lock:
                wait = relay.min_interval - (time.monotonic() - relay._last_request)
                if wait > 0:
                    await asyncio.sleep(wait)
                relay._last_request = time.monotonic()
        relay._audit("upstream_attempt", request_id=ident, attempt=index, route=route,
                     protocol=VERSION, request_sha256=digest)
        try:
            async with asyncio.timeout(options["attempt_timeout_seconds"]):
                if route == "primary":
                    content_type, payload = await primary(relay, encoded, options)
                else:
                    async with request_permit(relay):
                        content_type, payload = await fallback(body, options, ident, relay.audit_path)
                validate_response(payload, content_type, stream=body.get("stream", False))
            relay._audit("upstream_status", request_id=ident, attempt=index, route=route,
                         status=200, response_complete=True)
            return content_type, payload
        except asyncio.CancelledError:
            relay._audit("request_cancelled", request_id=ident, attempt=index, route=route)
            raise
        except Exception as error:
            relay._audit("upstream_error", request_id=ident, attempt=index, route=route,
                         error_type=type(error).__name__, http_status=getattr(error, "http_status", None),
                         reason_code=getattr(error, "reason_code", "upstream_transport_error"),
                         bytes_forwarded=0)
            if index == len(routes):
                failed.add(digest)
                relay._technical_exhaustions = getattr(relay, "_technical_exhaustions", 0) + 1
                raise TechnicalRetryExhausted("responses") from error
            if route == "primary" and routes[index] == "primary":
                delay = min(options["backoff_max_seconds"], options["backoff_seconds"] * 2 ** (index - 1))
                relay._audit("upstream_backoff", request_id=ident, attempt=index, seconds=delay)
                await asyncio.sleep(delay)


def install_relay(relay_class, options):
    """Replace this process's vendor method, preserving source hashes on disk."""
    if getattr(relay_class, "_local_recovery_version", None):
        if relay_class._local_recovery_options != options:
            raise ValueError("Cannot mix retry policies in one episode process")
        return
    original_init = relay_class.__init__

    def initialize(self, *args, **kwargs):
        # The proxy's caller deadline must cover the bounded primary/fallback
        # attempts, not expire while the host is still recovering the request.
        kwargs["timeout"] = max(float(kwargs.get("timeout", 300)), transport_budget(options))
        original_init(self, *args, **kwargs)

    async def forward(self, ident, encoded):
        started = time.monotonic()
        exhausted_before = getattr(self, "_technical_exhaustions", 0)
        self.summary["requests"] += 1
        self._audit("request_body", request_id=ident, body=json.loads(encoded))
        headers_sent = False
        try:
            async with asyncio.timeout(transport_budget(options)):
                content_type, payload = await complete_request(self, ident, encoded, options)
            # No token, partial call, or HTTP-success header is exposed until a
            # complete response is available. After this point there is NO retry.
            self._audit("response_body", request_id=ident, status=200,
                        body=payload.decode("utf-8"), complete=True)
            headers_sent = True  # An unsuccessful write may still have delivered bytes.
            await self._write({"type": "headers", "id": ident, "status": 200,
                               "headers": {"content-type": content_type}})
            for offset in range(0, len(payload), 65536):
                await self._write({"type": "chunk", "id": ident,
                                   "data": base64.b64encode(payload[offset:offset + 65536]).decode()})
            await self._write({"type": "end", "id": ident})
            self.summary["http_successes"] += 1
        except asyncio.CancelledError:
            self.summary["cancelled"] += 1
            raise
        except Exception as error:
            self.summary["upstream_errors"] += 1
            self._audit("request_error", request_id=ident, error_type=type(error).__name__, headers_sent=headers_sent)
            if headers_sent:
                self._technical_delivery_failures = getattr(self, "_technical_delivery_failures", 0) + 1
                await self._write({"type": "abort", "id": ident, "code": "response_delivery_failed_no_replay"})
            else:
                # Non-retryable to Codex: this host already spent the budget.
                # Repeated identical requests are blocked before any new API call.
                if getattr(self, "_technical_exhaustions", 0) == exhausted_before:
                    # Includes the enclosing deadline (e.g. a stalled permit or
                    # local proxy), not only complete_request's final failure.
                    self._technical_exhaustions = exhausted_before + 1
                    failed = getattr(self, "_technical_failed_bodies", set())
                    failed.add(hashlib.sha256(encoded).hexdigest())
                    self._technical_failed_bodies = failed
                await self._error(ident, 400, "local_technical_retries_exhausted")
        finally:
            self._audit("request_end", request_id=ident, elapsed_sec=round(time.monotonic() - started, 3),
                        whole_episode_restarted=False)

    relay_class.__init__, relay_class._forward = initialize, forward
    relay_class._local_recovery_version = VERSION
    relay_class._local_recovery_options = dict(options)
