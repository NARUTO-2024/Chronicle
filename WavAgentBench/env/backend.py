"""Abstract ContainerBackend interface (pluggable for any Docker/K8s/cloud sandbox)."""
from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class ExecResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


class ContainerBackend(ABC):
    """Minimal 4-method container interface.

    Subclass this to plug in any container runtime (local Docker, Kubernetes,
    Modal, E2B, etc.) without modifying WavAgentBench.
    """

    @abstractmethod
    def start(
        self,
        image: str,
        *,
        env: Mapping[str, str] | None = None,
        workdir: str = "/workspace",
    ) -> str:
        """Start a container from `image` and return its `container_id`."""
        raise NotImplementedError

    @abstractmethod
    def copy_in(self, container_id: str, local_path: str, remote_path: str) -> None:
        """Copy a local file or directory into `remote_path` inside the container."""
        raise NotImplementedError

    @abstractmethod
    def exec(
        self,
        container_id: str,
        cmd: Sequence[str],
        *,
        timeout: int = 120,
        stdin_text: str | None = None,
    ) -> ExecResult:
        """Execute `cmd` inside `container_id` and return `ExecResult`."""
        raise NotImplementedError

    @abstractmethod
    def stop(self, container_id: str) -> None:
        """Stop and remove `container_id`."""
        raise NotImplementedError


class LocalDockerBackend(ContainerBackend):
    """Reference local Docker CLI backend (zero external dependencies)."""

    def start(
        self,
        image: str,
        *,
        env: Mapping[str, str] | None = None,
        workdir: str = "/workspace",
    ) -> str:
        cmd = ["docker", "run", "-d", "-w", workdir]
        for k, v in (env or {}).items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend([image, "sleep", "infinity"])
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return proc.stdout.strip()

    def copy_in(self, container_id: str, local_path: str, remote_path: str) -> None:
        subprocess.run(["docker", "cp", local_path, f"{container_id}:{remote_path}"], check=True)

    def exec(
        self,
        container_id: str,
        cmd: Sequence[str],
        *,
        timeout: int = 120,
        stdin_text: str | None = None,
    ) -> ExecResult:
        full_cmd = ["docker", "exec", "-i", container_id, *cmd]
        proc = subprocess.run(
            full_cmd,
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return ExecResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

    def stop(self, container_id: str) -> None:
        subprocess.run(["docker", "rm", "-f", container_id], check=False, capture_output=True)
