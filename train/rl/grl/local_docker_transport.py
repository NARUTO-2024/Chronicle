"""Local Docker container transport and trajectory pool for Chronicle Stage 3 RL.

Replaces proprietary cluster transports with standard local Docker CLI operations
via `LocalDockerBackend`.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

SHARED = "local_docker"


class BranchWallClockTimeout(TimeoutError):
    """Raised when a rollout branch exceeds its configured wall-clock budget."""


class ContainerProvider:
    """Lightweight local Docker container lifecycle wrapper."""

    def __init__(self, image: str = "python:3.12-slim", workdir: str = "/workspace") -> None:
        self.image = image
        self.workdir = workdir
        self.container_id: str | None = None

    def start(self, image: str | None = None, env: dict[str, str] | None = None) -> str:
        cmd = ["docker", "run", "-d", "-w", self.workdir]
        for k, v in (env or {}).items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend([image or self.image, "sleep", "infinity"])
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        self.container_id = proc.stdout.strip()
        return self.container_id

    def stop(self) -> None:
        if self.container_id:
            subprocess.run(["docker", "rm", "-f", self.container_id], check=False, capture_output=True)
            self.container_id = None


class TrajectoryPool:
    """Concurrency-bounded pool for local Docker rollout branches."""

    def __init__(self, max_instances: int = 8) -> None:
        self.max_instances = max(1, int(max_instances))
        self._sem = asyncio.Semaphore(self.max_instances)

    async def run(self, coro_factory: Callable[[], Any]) -> Any:
        async with self._sem:
            return await coro_factory()


async def shell(
    box: Any,
    cmd: Sequence[str | Path],
    *,
    seconds: int = 120,
) -> str:
    """Execute a shell command inside a local Docker container or sandbox handle."""
    argv = [str(c) for c in cmd]
    cid = getattr(box, "container_id", None) or (box if isinstance(box, str) else None)
    if cid:
        full_cmd = ["docker", "exec", cid, *argv]
    else:
        full_cmd = argv
    proc = await asyncio.to_thread(
        subprocess.run,
        full_cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=seconds,
    )
    return proc.stdout


async def upload(
    box: Any,
    local_path: str | Path,
    remote_path: str | Path,
    *,
    digest: str | None = None,
    progress: Callable[[int, int], Any] | None = None,
) -> None:
    """Copy a local file into a container via `docker cp`."""
    src = Path(local_path)
    total = src.stat().st_size if src.is_file() else 0
    cid = getattr(box, "container_id", None) or (box if isinstance(box, str) else None)
    if not cid:
        raise RuntimeError("upload() requires a container_id handle")
    await asyncio.to_thread(
        subprocess.run,
        ["docker", "cp", str(src), f"{cid}:{remote_path}"],
        check=True,
    )
    if progress is not None:
        progress(total, total)


def bind_relocated_inputs(config: dict[str, Any], branchdir: Path) -> dict[str, Any]:
    """Return config unchanged for local filesystem paths."""
    return config


def verify_binding(config: dict[str, Any], branchdir: Path) -> None:
    """Verify branch directory exists for local Docker execution."""
    Path(branchdir).mkdir(parents=True, exist_ok=True)


async def run_episode(
    sandbox: Any,
    *,
    config: dict[str, Any],
    task: dict[str, Any],
    branch_dir: Path,
    seed: int = 42,
    branch_id: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run one live Docker episode using `grl.runtime.run_branch`."""
    from .runtime import run_branch

    return await run_branch(config, task, branch_dir, seed, branch_id=branch_id)


async def collect_native_branch(
    pool: TrajectoryPool,
    branch_dir: Path,
    branch_id: str,
    episode_fn: Callable[[Any], Any],
    *,
    wall_clock_seconds: float | None = None,
    **kwargs: Any,
) -> Any:
    """Execute an episode coroutine inside `pool` with an optional wall-clock timeout."""

    async def _runner() -> Any:
        provider = ContainerProvider()
        try:
            coro = episode_fn(provider)
            if wall_clock_seconds is not None:
                return await asyncio.wait_for(coro, timeout=wall_clock_seconds)
            return await coro
        except asyncio.TimeoutError as exc:
            raise BranchWallClockTimeout(
                f"Branch {branch_id} exceeded wall-clock limit ({wall_clock_seconds}s)"
            ) from exc
        finally:
            provider.stop()

    return await pool.run(_runner)
