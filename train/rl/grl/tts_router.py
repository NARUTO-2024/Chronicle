"""Atomic dynamic least-queued load balancer across local and remote CosyVoice vLLM TTS workers.

Design guarantees:
1. Atomic compare-and-increment selection under a single leaf lock (`_state_lock`) held only
   for O(1) in-memory integer operations (<10 microseconds) and NEVER across network/disk I/O,
   making deadlocks mathematically impossible (no lock nesting, no hold-and-wait across I/O).
2. Singleflight deduplication per `destination` WAV path so concurrent branches requesting the
   identical utterance share one synthesis result without cross-node CPFS `.wav.lock` contention.
3. Immediate failover across all healthy workers (e.g., 8 local + 20 remote = 28 workers) on
   HTTP 503 / transport error / transient InvalidAudio, plus cross-node CPFS visibility sync.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from .io import sha256_file


def wait_cpfs_audio_ready(dest: Path, expected_sha256: str, *, timeout: float = 6.0) -> bool:
    """Wait for a WAV written by a remote CPFS node to become visible and hash-consistent locally."""
    deadline = time.monotonic() + timeout
    parent = dest.parent
    attempt = 0
    while True:
        if dest.is_file():
            try:
                if dest.stat().st_size > 44 and sha256_file(dest) == expected_sha256:
                    return True
            except OSError:
                pass
        if time.monotonic() >= deadline:
            return False
        attempt += 1
        # Trigger CPFS directory dentry refresh when file was created on another node
        if attempt % 3 == 1:
            try:
                os.listdir(parent)
            except OSError:
                pass
        time.sleep(0.05)


def read_cached_tts_receipt(dest: Path, request: dict[str, Any]) -> dict[str, Any] | None:
    """Return existing verified receipt if `dest` and `dest.tts.json` are already complete on disk."""
    receipt_path = dest.with_suffix(".wav.tts.json")
    if not (receipt_path.is_file() and dest.is_file()):
        return None
    try:
        old = json.loads(receipt_path.read_text())
        req_id = old.get("request_identity") or {}
        if (
            old.get("status") == "ok"
            and old.get("utterance_id") == request.get("utterance_id")
            and req_id.get("voice_key") == request.get("voice_key")
            and old.get("frames", 0) > 0
            and old.get("audio_sha256")
            and sha256_file(dest) == old["audio_sha256"]
        ):
            return old
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


class AtomicTTSQueue:
    """Deadlock-free atomic least-queued endpoint selector."""

    def __init__(self, endpoints: list[str], *, cooldown_seconds: float = 3.0):
        unique = []
        seen = set()
        for ep in endpoints:
            clean = str(ep).rstrip("/")
            if clean and clean not in seen:
                seen.add(clean)
                unique.append(clean)
        if not unique:
            raise ValueError("AtomicTTSQueue requires at least one TTS endpoint")
        self._lock = threading.Lock()
        self._endpoints = unique
        self._in_flight: dict[str, int] = {ep: 0 for ep in unique}
        self._cooldown_until: dict[str, float] = {ep: 0.0 for ep in unique}
        self._rr_cursor = 0
        self._cooldown_seconds = float(cooldown_seconds)
        self.total_claims = 0
        self.total_failovers = 0

    @property
    def endpoints(self) -> list[str]:
        return list(self._endpoints)

    def claim(self, excluded: set[str] | None = None) -> str:
        """Atomically pick an idle (in_flight==0) or least-queued worker and increment its queue count."""
        excl = excluded or set()
        with self._lock:
            now = time.monotonic()
            n = len(self._endpoints)
            start = self._rr_cursor
            self._rr_cursor = (start + 1) % n
            rotated = [self._endpoints[(start + i) % n] for i in range(n)]

            candidates = [ep for ep in rotated if ep not in excl and self._cooldown_until.get(ep, 0.0) <= now]
            if not candidates:
                candidates = [ep for ep in rotated if ep not in excl]
            if not candidates:
                candidates = rotated

            # Python's min() is stable: among all idle (in_flight == 0) or tied minimum-queue endpoints,
            # it picks the first in `rotated`, distributing bursts evenly across all workers.
            chosen = min(candidates, key=lambda ep: self._in_flight[ep])
            self._in_flight[chosen] += 1
            self.total_claims += 1
            return chosen

    def release(self, endpoint: str, *, failed: bool = False) -> None:
        """Atomically decrement in-flight count and optionally apply short failure cooldown."""
        with self._lock:
            if endpoint in self._in_flight:
                self._in_flight[endpoint] = max(0, self._in_flight[endpoint] - 1)
                if failed:
                    self._cooldown_until[endpoint] = time.monotonic() + self._cooldown_seconds
                    self.total_failovers += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            in_flight = dict(self._in_flight)
            cooling = [ep for ep, ts in self._cooldown_until.items() if ts > now]
            return {
                "status": "ready",
                "worker_count": len(self._endpoints),
                "idle_workers": sum(1 for v in in_flight.values() if v == 0),
                "busy_workers": sum(1 for v in in_flight.values() if v > 0),
                "total_in_flight": sum(in_flight.values()),
                "cooling_workers": len(cooling),
                "total_claims": self.total_claims,
                "total_failovers": self.total_failovers,
                "in_flight": in_flight,
            }


class AtomicTTSRouterServer:
    """In-process async HTTP router exposing `/health` and `/synthesize` for all rollout subprocesses."""

    def __init__(
        self,
        endpoints: list[str],
        *,
        host: str = "0.0.0.0",
        port: int = 0,
        request_timeout: float = 300.0,
        max_attempts: int = 10,
        cpfs_sync_timeout: float = 6.0,
    ):
        self.queue = AtomicTTSQueue(endpoints)
        self.host = host
        self.port = int(port)
        self.request_timeout = float(request_timeout)
        self.max_attempts = max(2, int(max_attempts))
        self.cpfs_sync_timeout = float(cpfs_sync_timeout)

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.AbstractServer | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None

        self._inflight_by_dest: dict[str, asyncio.Future] = {}
        self.cache_hits = 0
        self.dedup_hits = 0

    @property
    def endpoint(self) -> str:
        connect_host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{connect_host}:{self.port}"

    def endpoint_for_ip(self, ip: str) -> str:
        return f"http://{ip}:{self.port}"

    def start(self, *, timeout: float = 15.0) -> "AtomicTTSRouterServer":
        if self._thread is not None:
            return self
        self._thread = threading.Thread(target=self._run_loop, name="grl-atomic-tts-router", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout):
            raise TimeoutError("AtomicTTSRouterServer failed to bind within timeout")
        if self._startup_error is not None:
            raise RuntimeError("AtomicTTSRouterServer failed to start") from self._startup_error
        return self

    def close(self) -> None:
        loop = self._loop
        stop_ev = self._stop_event
        if loop is not None and stop_ev is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_ev.set)
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:
            self._startup_error = exc
            self._ready.set()
        finally:
            try:
                loop.close()
            except Exception:
                pass

    async def _serve(self) -> None:
        import httpx

        self._stop_event = asyncio.Event()
        limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
        async with httpx.AsyncClient(timeout=self.request_timeout, limits=limits, trust_env=False) as http:
            self._server = await asyncio.start_server(
                lambda r, w: self._handle_client(r, w, http),
                host=self.host,
                port=self.port,
                reuse_address=True,
                backlog=256,
            )
            sockets = self._server.sockets or []
            if sockets:
                self.port = int(sockets[0].getsockname()[1])
            self._ready.set()
            await self._stop_event.wait()
            self._server.close()
            await self._server.wait_closed()

    async def _synthesize_deduped(self, http: Any, request: dict[str, Any]) -> dict[str, Any]:
        dest = Path(request["destination"]).resolve()
        dest_key = str(dest)

        cached = await asyncio.to_thread(read_cached_tts_receipt, dest, request)
        if cached is not None:
            self.cache_hits += 1
            return cached

        # Singleflight check runs synchronously on the router event loop (no await between check and set)
        existing = self._inflight_by_dest.get(dest_key)
        if existing is not None:
            self.dedup_hits += 1
            return await asyncio.shield(existing)

        fut = asyncio.get_running_loop().create_future()
        self._inflight_by_dest[dest_key] = fut
        try:
            result = await self._dispatch_with_failover(http, request, dest)
            if not fut.done():
                fut.set_result(result)
            return result
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            self._inflight_by_dest.pop(dest_key, None)

    async def _dispatch_with_failover(self, http: Any, request: dict[str, Any], dest: Path) -> dict[str, Any]:
        import httpx

        tried: set[str] = set()
        last_error: str = "unknown TTS error"
        last_status: int = 503

        for attempt in range(1, self.max_attempts + 1):
            if len(tried) >= len(self.queue.endpoints):
                tried.clear()
            ep = self.queue.claim(excluded=tried)
            tried.add(ep)
            failed = False
            try:
                resp = await http.post(ep + "/synthesize", json=request)
                if resp.status_code != 200:
                    last_status = resp.status_code
                    detail = resp.text[:400]
                    invalid_audio = resp.status_code == 400 and "InvalidAudio" in detail
                    retryable = resp.status_code in (408, 429) or resp.status_code >= 500 or invalid_audio
                    failed = True
                    last_error = f"{ep} HTTP {resp.status_code}: {detail}"
                    if not retryable:
                        raise ValueError(last_error)
                else:
                    value = resp.json()
                    expected_sha = value.get("audio_sha256")
                    if (
                        value.get("status") != "ok"
                        or value.get("utterance_id") != request.get("utterance_id")
                        or value.get("frames", 0) <= 0
                        or not expected_sha
                    ):
                        failed = True
                        last_error = f"{ep} invalid receipt payload"
                    else:
                        visible = await asyncio.to_thread(
                            wait_cpfs_audio_ready, dest, expected_sha, timeout=self.cpfs_sync_timeout
                        )
                        if not visible:
                            failed = True
                            last_error = f"{ep} audio not visible or hash mismatch on CPFS: {dest}"
                        else:
                            value["routed_endpoint"] = ep
                            value["router_attempt"] = attempt
                            return value
            except (httpx.HTTPError, OSError, asyncio.TimeoutError) as exc:
                failed = True
                last_error = f"{ep} {type(exc).__name__}: {exc}"
            finally:
                self.queue.release(ep, failed=failed)

            if attempt < self.max_attempts:
                await asyncio.sleep(min(2.0, 0.15 * attempt))

        raise RuntimeError(f"TTS router exhausted {self.max_attempts} failover attempts; last_status={last_status}, last_error={last_error}")

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, http: Any) -> None:
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not request_line:
                return
            parts = request_line.decode("latin-1", errors="replace").strip().split()
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "Malformed HTTP request line"})
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]

            content_length = 0
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=30.0)
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                decoded = hline.decode("latin-1", errors="replace")
                if ":" in decoded:
                    k, v = decoded.split(":", 1)
                    if k.strip().lower() == "content-length":
                        content_length = int(v.strip())

            if method == "GET" and path == "/health":
                snap = self.queue.snapshot()
                snap["cache_hits"] = self.cache_hits
                snap["dedup_hits"] = self.dedup_hits
                snap["inflight_destinations"] = len(self._inflight_by_dest)
                await self._send_json(writer, 200, snap)
                return

            if method == "POST" and path == "/synthesize":
                if not 0 < content_length < 2 * 1024 * 1024:
                    await self._send_json(writer, 400, {"error": "Invalid Content-Length"})
                    return
                body = await asyncio.wait_for(reader.readexactly(content_length), timeout=30.0)
                payload = json.loads(body.decode("utf-8"))
                try:
                    value = await self._synthesize_deduped(http, payload)
                    await self._send_json(writer, 200, value)
                except ValueError as exc:
                    await self._send_json(writer, 400, {"error": str(exc)})
                except Exception as exc:
                    await self._send_json(writer, 503, {"error": str(exc)[:600]})
                return

            await self._send_json(writer, 404, {"error": "Not found"})
        except Exception:
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    @staticmethod
    async def _send_json(writer: asyncio.StreamWriter, status: int, payload: dict[str, Any]) -> None:
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 503: "Service Unavailable"}.get(status, "Error")
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(header + data)
        await writer.drain()
