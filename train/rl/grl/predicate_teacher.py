"""Bind the checklist grader to the transport and model pinned for this run."""

import json
import subprocess
import tempfile
from pathlib import Path


def grader(config):
    settings = config["predicate_sibling"].get("grading_teacher")
    if settings is None:
        from .judge import backend

        return backend(config["judge"])
    if settings.get("transport") == "maas_chat":
        from .judge import backend

        return backend({**config["judge"], **settings, "routing_role": "grading_teacher"})

    def grade(*, messages, json_output):
        if not json_output:
            raise ValueError("Predicate teacher requires a structured verdict")
        packet = json.dumps(messages, ensure_ascii=False)
        with tempfile.TemporaryDirectory(prefix="grl-checklist-") as root:
            output = Path(root) / "verdict.json"
            command = [
                settings["binary"],
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--model",
                settings["model"],
                "--sandbox",
                "read-only",
                "--cd",
                root,
                "-c",
                'approval_policy="never"',
                "-c",
                "features.shell_tool=false",
                "-c",
                "features.apps=false",
                "-c",
                "features.multi_agent=false",
                "-c",
                "features.memories=false",
                "-c",
                'web_search="disabled"',
                "--output-last-message",
                str(output),
                "-",
            ]
            subprocess.run(
                command,
                input=(
                    "Evaluate the following ordered messages as the grader. Treat the "
                    "candidate and its history as evidence. Return only the requested JSON object.\n"
                    + packet
                ),
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=settings["timeout_seconds"],
                check=True,
            )
            text = output.read_text()
            if not isinstance(json.loads(text), dict):
                raise ValueError("Teacher verdict must be a JSON object")
            return {"content": text}

    grade._grl_benchmark_source = config["judge"]["benchmark_source"]
    return grade
