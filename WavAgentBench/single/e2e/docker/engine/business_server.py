#!/usr/bin/env python3
"""In-container stateful HTTP server for native ToolSandbox / tau2-bench E2E execution & evaluation.

Started once per episode inside the ToolSandbox / tau2-bench container:
  /opt/engine-venv/bin/python -u /tmp/engine/business_server.py --packet /tmp/engine/packet.json --port 18765
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import session_business_engine as sbe  # noqa: E402
import session_structured as ss  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", default="")
    ap.add_argument("--source", default="")
    ap.add_argument("--port", type=int, default=18765)
    args = ap.parse_args()

    if args.packet:
        packet = json.loads(Path(args.packet).read_text(encoding="utf-8"))
    elif args.source:
        src = json.loads(Path(args.source).read_text(encoding="utf-8"))
        packet = {
            "benchmark": src["benchmark"],
            "source_id": src["task_id"],
            "environment": src["environment"],
            "original_requirements": (src.get("original_task") or {}).get("original_requirements", ""),
        }
    else:
        raise ValueError("Either --packet or --source is required")
    with contextlib.redirect_stdout(sys.stderr):
        engine = sbe.Tau(packet) if packet["benchmark"] == "tau2-bench" else sbe.ToolSandbox(packet)

    init_info = {
        "ok": True,
        "schemas": engine.schemas,
        "instructions": engine.instructions,
        "user_schemas": getattr(engine, "user_schemas", []),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a) -> None:
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, init_info)
            elif self.path == "/snapshot":
                try:
                    with contextlib.redirect_stdout(sys.stderr):
                        snap = engine.snapshot()
                    self._send(200, {"ok": True, "snapshot": snap})
                except Exception as exc:
                    self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            else:
                self._send(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(ln) if ln > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
                with contextlib.redirect_stdout(sys.stderr):
                    if self.path == "/call":
                        res = engine.call(req["name"], req.get("arguments") or {})
                        self._send(200, {"ok": True, "result": res})
                    elif self.path == "/user_call":
                        res = engine.user_call(req["name"], req.get("arguments") or {})
                        self._send(200, {"ok": True, "result": res})
                    elif self.path == "/public":
                        res = engine.public(req["role"], req.get("text") or "")
                        self._send(200, {"ok": True, "result": res})
                    elif self.path == "/evaluate":
                        src_obj = req.get("source")
                        if src_obj is None and req.get("source_path"):
                            src_obj = json.loads(Path(req["source_path"]).read_text(encoding="utf-8"))
                        res = ss.evaluate_live_engine(
                            engine,
                            src_obj,
                            req.get("termination") or "agent_stop",
                            judge_config=req.get("judge_config"),
                        )
                        self._send(200, {"ok": True, "result": res})
                    else:
                        self._send(404, {"ok": False, "error": "not_found"})
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"BUSINESS_SERVER_READY port={args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
