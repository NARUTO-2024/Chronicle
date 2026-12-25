"""Paths, persistence, and portable runtime bootstrap for Naruto Multi-Task E2E."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path
from events import Progress

ROOT = Path(__file__).resolve().parent
NARUTO_ROOT = ROOT.parents[1]
BENCH = ROOT.parent / "e2e_single_200"
VENDOR = BENCH / "vendor/gander_e2e"
WORKSPACE = Path(os.environ.get("GANDER_WORKSPACE") or ".")
DOCKER = Path(os.environ.get("DOCKER_BIN") or shutil.which("docker") or "docker")
_lock = threading.Lock()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
        out.flush()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as inp:
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bootstrap(credentials=True):
    """Add bundled e2e_single_200 src & vendor paths without external workspace dependencies.

    Configure API credentials via standard environment variables (`OPENAI_API_KEY`,
    `LLM_API_KEY`, `LLM_BASE_URL`, `QWEN_API_KEY`, etc.).
    """
    sys.dont_write_bytecode = True
    src_dir = BENCH / "src"
    for p in (
        src_dir,
        VENDOR,
        VENDOR / "vendor",
        VENDOR / "vendor/gander_runtime",
        VENDOR / "vendor/minicpm_ft",
        VENDOR / "vendor/service",
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    if credentials:
        # Mirror OPENAI_API_KEY / LLM_API_KEY into QWEN_API_KEY if unset by caller.
        fallback_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if fallback_key and not os.environ.get("QWEN_API_KEY"):
            os.environ["QWEN_API_KEY"] = fallback_key
    try:
        import gander_snapshot.common as _gcommon
        _gcommon.PROJECT_ROOT = BENCH.resolve()
        import gander_snapshot.backend_adapter as _gadapter
        _gadapter.VENDOR = VENDOR / "vendor"
    except Exception:
        pass


class Trace:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.progress = Progress()
        self.rows = []

    def __call__(self, event, **fields):
        row = {'event': event, 'timestamp': time.time(), **fields}
        self.rows.append(row)
        append(self.directory / 'trace.jsonl', row)
        if event == 'simulator_decision':
            append(self.directory / 'decisions.jsonl', {'at': row['timestamp'], **fields})
        elif event == 'discarded_generation':
            append(self.directory / 'discarded_generations.jsonl', row)
        if event == 'backend_appserver_event':
            # Reuse the original watchdog's definition of real native activity;
            # account, token-usage and rate-limit notifications are not progress.
            try:
                if str(ROOT.parent / 'scripts/ops') not in sys.path:
                    sys.path.insert(0, str(ROOT.parent / 'scripts/ops'))
                from inactivity_activity import _native_event
            except ImportError:
                def _native_event(msg):
                    if not isinstance(msg, dict):
                        return False
                    method = str(msg.get('method') or '')
                    if not method:
                        return 'id' in msg
                    low = method.lower()
                    return not any(k in low for k in ('account', 'token', 'rate_limit', 'ratelimit', 'heartbeat', 'ping'))
            if _native_event(fields.get('message')):
                self.progress.mark()
        elif event in {'public_reply', 'trusted_turn_bound', 'backend_context_received',
                     'frontend_tool_call', 'frontend_tool_result', 'business_tool_result',
                     'worker_tool_result'}:
            self.progress.mark()
