"""Built-in Sandbox lifecycle for WavAgentBench `tool` and `e2e` tracks.

Completely decoupled from the container provider (`ContainerBackend`) and from the
evaluated frontbrain model (`HarnessProfile`). Each sandbox implements 3 clean stages:
  1. `init_env()`        — load task Docker image and restore initial state
  2. `activate_worker()` — activate tool worker (`tool`) or Codex/backbrain (`e2e`)
  3. `verify()`          — run native acceptance checks inside the container and clean up
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Mapping

from .backend import ContainerBackend

BENCH_ROOT = Path(__file__).resolve().parents[1]


class ToolSandbox:
    """Backend-agnostic sandbox for WavAgentBench / tool (90 samples)."""

    WORKER_MAP = {
        "tau2-bench": ("tau_worker.py", "tau2"),
        "toolsandbox": ("tool_worker.py", "toolsandbox"),
        "officebench": ("office_worker.py", "officebench"),
    }

    def __init__(self, backend: ContainerBackend, sample_dir: str | Path) -> None:
        self.backend = backend
        self.sample_dir = Path(sample_dir).resolve()
        self.history = json.loads((self.sample_dir / "history.json").read_text(encoding="utf-8"))
        self.checklist = json.loads((self.sample_dir / "checklist.json").read_text(encoding="utf-8"))
        self.source = str((self.history.get("metadata") or {}).get("source") or "")
        self.container_id: str | None = None
        self.worker_remote = "/workspace/worker.py"
        self.state_remote = "/workspace/state.json"

    def resolve_image(self) -> str:
        images_cfg = BENCH_ROOT / "tool/docker/images.json"
        if not images_cfg.is_file():
            images_cfg = self.sample_dir.parent.parent / "docker/images.json"
        if images_cfg.is_file():
            data = json.loads(images_cfg.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if isinstance(data.get("images"), list):
                    src_l = self.source.lower()
                    for item in data["images"]:
                        if not isinstance(item, dict) or not item.get("image"):
                            continue
                        item_src = str(item.get("source") or "").lower()
                        if src_l and (src_l == item_src or src_l in item_src or item_src in src_l):
                            return str(item["image"])
                entry = data.get(self.source) or data.get(self.history.get("sample_id")) or {}
                if isinstance(entry, str):
                    return entry
                if isinstance(entry, dict) and entry.get("image"):
                    return str(entry["image"])
        return "python:3.12-slim"

    def init_env(self, *, extra_env: Mapping[str, str] | None = None) -> str:
        """Stage 1: Start container from sample image and copy worker + initial state."""
        image = self.resolve_image()
        self.container_id = self.backend.start(image, env=extra_env, workdir="/workspace")
        worker_file = self.WORKER_MAP.get(self.source, ("tool_worker.py", "generic"))[0]
        local_worker = BENCH_ROOT / "tool/docker" / worker_file
        if local_worker.is_file():
            self.backend.copy_in(self.container_id, str(local_worker), self.worker_remote)
        self.backend.copy_in(self.container_id, str(self.sample_dir / "checklist.json"), self.state_remote)
        return self.container_id

    def activate_worker(self) -> dict[str, Any]:
        """Stage 2: Initialize the business-tool worker inside the container."""
        if not self.container_id:
            raise RuntimeError("Call init_env() before activate_worker()")
        res = self.backend.exec(
            self.container_id,
            ["python3", self.worker_remote, "--mode", "start", "--state", self.state_remote],
            timeout=180,
        )
        return {"ok": res.ok, "stdout": res.stdout, "stderr": res.stderr}

    def call_tool(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Execute one business tool call inside the container and return its receipt."""
        if not self.container_id:
            raise RuntimeError("Sandbox not initialized")
        payload = json.dumps({"name": name, "arguments": dict(arguments)}, ensure_ascii=False)
        res = self.backend.exec(
            self.container_id,
            ["python3", self.worker_remote, "--mode", "call", "--state", self.state_remote],
            stdin_text=payload,
            timeout=120,
        )
        if not res.ok:
            return {"error": res.stderr.strip() or res.stdout.strip() or f"exit={res.returncode}"}
        try:
            return json.loads(res.stdout)
        except Exception:
            return {"content": res.stdout.strip()}

    def verify(self, final_reply: str = "") -> dict[str, Any]:
        """Stage 3: Run native acceptance checks inside the container."""
        if not self.container_id:
            raise RuntimeError("Sandbox not initialized")
        payload = json.dumps({"finish": final_reply}, ensure_ascii=False)
        res = self.backend.exec(
            self.container_id,
            ["python3", self.worker_remote, "--mode", "finish", "--state", self.state_remote],
            stdin_text=payload,
            timeout=180,
        )
        if not res.ok:
            return {"passed": False, "error": res.stderr.strip() or res.stdout.strip()}
        try:
            parsed = json.loads(res.stdout)
            return {"passed": bool(parsed.get("passed", parsed.get("native_matched", False))), "details": parsed}
        except Exception:
            return {"passed": False, "raw": res.stdout.strip()}

    def close(self) -> None:
        if self.container_id:
            cid, self.container_id = self.container_id, None
            self.backend.stop(cid)

    def __enter__(self) -> "ToolSandbox":
        self.init_env()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class E2ESandbox:
    """Backend-agnostic sandbox for WavAgentBench `single/e2e` and `multi/e2e`."""

    def __init__(self, backend: ContainerBackend, task_dir: str | Path) -> None:
        self.backend = backend
        self.task_dir = Path(task_dir).resolve()
        self.container_id: str | None = None
        self.task_spec = self._load_task_spec()

    def _load_task_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"task_id": self.task_dir.name}
        for name in ("sample.json", "task.json", "metadata.json"):
            p = self.task_dir / name
            if p.is_file():
                spec.update(json.loads(p.read_text(encoding="utf-8")))
                break
        env_p = self.task_dir / "environment.json"
        if env_p.is_file():
            env = json.loads(env_p.read_text(encoding="utf-8"))
            manifest = (env.get("original_environment") or {}).get("manifest") or {}
            spec.setdefault("docker_image", manifest.get("image") or env.get("image_reference") or "")
            spec.setdefault("archive_id", env.get("image_archive_id") or "")
            spec.setdefault("workspace", manifest.get("workspace") or "/workspace")
        # Also consult track-level docker/images.json manifest if present
        images_json = self.task_dir.parent.parent / "docker/images.json"
        if images_json.is_file():
            entry = json.loads(images_json.read_text(encoding="utf-8")).get(self.task_dir.name)
            if isinstance(entry, dict):
                if entry.get("image"):
                    spec["docker_image"] = entry["image"]
                if entry.get("archive_id"):
                    spec["archive_id"] = entry["archive_id"]
                if entry.get("workspace"):
                    spec["workspace"] = entry["workspace"]
                spec["kind"] = entry.get("kind", "")
        return spec

    def resolve_image(self) -> str:
        return str(
            self.task_spec.get("docker_image")
            or self.task_spec.get("image")
            or "python:3.12-slim"
        )

    def resolve_oci_archive_dir(self) -> Path | None:
        arch_id = str(self.task_spec.get("archive_id") or "").strip()
        if not arch_id:
            return None
        cand = self.task_dir.parent.parent / "docker/images/oci" / arch_id
        return cand if cand.is_dir() else None

    def init_env(self, *, extra_env: Mapping[str, str] | None = None) -> str:
        """Stage 1: Start container from task image and copy task workspace assets."""
        self.container_id = self.backend.start(self.resolve_image(), env=extra_env, workdir="/workspace")
        for sub in ("notes", "workspace", "files"):
            p = self.task_dir / sub
            if p.is_dir():
                self.backend.copy_in(self.container_id, str(p), f"/workspace/{sub}")
        return self.container_id

    def activate_codex(
        self,
        *,
        codex_cmd: str = "codex",
        model: str = "",
        api_base: str = "",
    ) -> dict[str, Any]:
        """Stage 2: Verify/activate the backbrain Codex runtime inside the container."""
        if not self.container_id:
            raise RuntimeError("Call init_env() before activate_codex()")
        check = self.backend.exec(self.container_id, ["which", codex_cmd], timeout=30)
        return {
            "codex_ready": check.ok,
            "codex_bin": check.stdout.strip(),
            "model": model,
            "api_base": api_base,
            "stderr": check.stderr.strip(),
        }

    def dispatch_to_codex(
        self,
        instruction: str,
        *,
        codex_cmd: str = "codex",
        timeout: int = 300,
    ) -> dict[str, Any]:
        """Run one delegated backbrain instruction via Codex inside the container."""
        if not self.container_id:
            raise RuntimeError("Sandbox not initialized")
        res = self.backend.exec(
            self.container_id,
            [codex_cmd, "exec", "--full-auto", instruction],
            timeout=timeout,
        )
        return {
            "ok": res.ok,
            "returncode": res.returncode,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
        }

    def verify(self, *, verify_cmd: list[str] | None = None) -> dict[str, Any]:
        """Stage 3: Run the task's native verification script inside the container (non-login bash -c)."""
        if not self.container_id:
            raise RuntimeError("Sandbox not initialized")
        if verify_cmd is not None:
            cmd = ["bash", "-c", verify_cmd] if isinstance(verify_cmd, str) else list(verify_cmd)
            res = self.backend.exec(self.container_id, cmd, timeout=300)
            return {"passed": res.ok, "returncode": res.returncode, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}

        import importlib.util
        import shlex
        import uuid

        bench = str(self.task_spec.get("benchmark") or "")
        ev_dir = self.task_dir / "evaluation"
        ev_assets = ev_dir / "assets"
        ev_src = ev_dir / "source.json"

        # 1. OfficeBench
        if "OfficeBench" in bench and (ev_assets / "run_office.py").is_file():
            self.backend.exec(self.container_id, ["rm", "-rf", "/tmp/eval_pkg"], timeout=30)
            self.backend.copy_in(self.container_id, str(ev_dir), "/tmp/eval_pkg")
            res = self.backend.exec(
                self.container_id,
                ["bash", "-c", "python3 /tmp/eval_pkg/assets/run_office.py /tmp/eval_pkg/assets/acceptance.json /testbed"],
                timeout=180,
            )
            for line in (res.stdout or "").splitlines():
                if line.startswith("GANDER_NATIVE_JSON="):
                    parsed = json.loads(line.removeprefix("GANDER_NATIVE_JSON="))
                    return {"passed": bool(parsed.get("passed")), "mode": "officebench", **parsed}
            return {"passed": False, "mode": "officebench", "returncode": res.returncode, "stdout": res.stdout[-1500:], "stderr": res.stderr[-1500:]}

        # 2. SWE-TaskFlow (non-login bash -c + before_repo_set_cmd last line + run_script.sh + parser.py)
        if bench == "SWE-TaskFlow" and ev_src.is_file() and (ev_assets / "run_script.sh").is_file():
            src = json.loads(ev_src.read_text(encoding="utf-8"))
            c = src.get("evaluation_contract") or {}
            native_env = (src.get("environment") or {}).get("native") or {}
            remote = "/tmp/eval_pkg"
            self.backend.exec(self.container_id, ["rm", "-rf", remote], timeout=30)
            self.backend.copy_in(self.container_id, str(ev_assets), f"{remote}/assets")
            before_cmd = str(native_env.get("before_repo_set_cmd") or "").strip()
            if before_cmd:
                prepare = before_cmd.splitlines()[-1].strip()
                if prepare:
                    self.backend.exec(self.container_id, ["bash", "-c", prepare], timeout=90)
            def _parse_list_str(raw_v: Any) -> list[Any]:
                if isinstance(raw_v, list):
                    return raw_v
                if not isinstance(raw_v, str) or not raw_v.strip():
                    return []
                s = raw_v.strip()
                if s.startswith("["):
                    try:
                        val = json.loads(s)
                        if isinstance(val, list):
                            return val
                    except Exception:
                        try:
                            val = ast.literal_eval(s)
                            if isinstance(val, list):
                                return val
                        except Exception:
                            pass
                return [s]

            sel_raw = _parse_list_str(c.get("selected_test_files_to_run") or [])
            selected = ",".join(str(x) for x in sel_raw)
            res = self.backend.exec(
                self.container_id,
                ["bash", "-c", f"bash {shlex.quote(remote + '/assets/run_script.sh')} {shlex.quote(selected)}"],
                timeout=240,
            )
            parser_path = ev_assets / "parser.py"
            if parser_path.is_file():
                spec = importlib.util.spec_from_file_location(f"tf_parser_{uuid.uuid4().hex[:8]}", parser_path)
                mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
                assert spec and spec.loader
                spec.loader.exec_module(mod)
                rows = mod.parse_test_output(res.stdout or "", res.stderr or "")
                mapping = {r.name: getattr(r.status, "name", str(r.status)) for r in rows}
                f2p = _parse_list_str(c.get("fail_to_pass") or [])
                p2p = _parse_list_str(c.get("pass_to_pass") or [])
                required = set(str(x) for x in f2p) | set(str(x) for x in p2p)
                passed = {name for name, val in mapping.items() if val == "PASSED"}
                return {
                    "passed": bool(required) and (required <= passed),
                    "mode": "swe_taskflow_native",
                    "returncode": res.returncode,
                    "required_count": len(required),
                    "passed_count": len(required & passed),
                    "missing_or_failed": sorted(required - passed)[:20],
                }
            return {"passed": res.ok, "mode": "swe_taskflow_script", "returncode": res.returncode}

        # 3. SWE-bench_Lite (non-login bash -c eval.sh)
        if "SWE-bench" in bench and (ev_assets / "eval.sh").is_file():
            remote = "/tmp/eval_pkg"
            self.backend.exec(self.container_id, ["rm", "-rf", remote], timeout=30)
            self.backend.copy_in(self.container_id, str(ev_assets), f"{remote}/assets")
            res = self.backend.exec(self.container_id, ["bash", "-c", f"bash {remote}/assets/eval.sh"], timeout=240)
            return {"passed": res.ok, "mode": "swe_bench_lite_native", "returncode": res.returncode, "stdout": res.stdout[-1500:], "stderr": res.stderr[-1500:]}

        # 4. SWE-Together / SWE-Interact native test scripts
        for rel_script in ("tests/test.sh", "steps/05_test_handoff/tests/canonical_test.sh"):
            if (ev_assets / rel_script).is_file():
                remote = "/tmp/eval_pkg"
                self.backend.exec(self.container_id, ["rm", "-rf", remote], timeout=30)
                self.backend.copy_in(self.container_id, str(ev_assets), f"{remote}/assets")
                res = self.backend.exec(self.container_id, ["bash", "-c", f"bash {remote}/assets/{rel_script}"], timeout=240)
                return {"passed": res.ok, "mode": "swe_script_native", "script": rel_script, "returncode": res.returncode, "stdout": res.stdout[-1500:], "stderr": res.stderr[-1500:]}

        # Default fallback
        cmd = self.task_spec.get("verify_cmd") or ["pytest", "-q"]
        if isinstance(cmd, str):
            cmd = ["bash", "-c", cmd]
        res = self.backend.exec(self.container_id, cmd, timeout=300)
        return {"passed": res.ok, "returncode": res.returncode, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}

    def close(self) -> None:
        if self.container_id:
            cid, self.container_id = self.container_id, None
            self.backend.stop(cid)

    def __enter__(self) -> "E2ESandbox":
        self.init_env()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
