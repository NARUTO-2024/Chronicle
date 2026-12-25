"""Virtual read-only observer for zero-container Simulated Backbrain episodes.

Implements the exact read-only observer tool interface used by the User Simulator:
  - observe_list
  - observe_file
  - observe_spreadsheet
  - observe_document
backed purely by `virtual_observations[current_stage]` with incrementing `state_revision`.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import PurePosixPath
from typing import Any


def _digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_rel(rel: str | None) -> str:
    if not rel or rel.strip() in ("", ".", "./", "/"):
        return ""
    cleaned = rel.strip().lstrip("/")
    parts = [p for p in PurePosixPath(cleaned).parts if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError("Relative task paths only; '..' forbidden")
    return "/".join(parts)


class SimVirtualObserver:
    """In-memory virtual read-only observer driven by SimBackBrainEngine state stages."""

    def __init__(self, script: dict[str, Any], *, resource_name: str = "workspace"):
        self.script = script
        self.resource_name = resource_name
        self.state_revision: int = 0
        self.current_stages: dict[str, str] = {scope: "initial" for scope in script["tasks"]}
        self.file_overrides: dict[str, dict[str, Any]] = {scope: {} for scope in script["tasks"]}
        self.observations: list[dict[str, Any]] = []

    def snapshot(self) -> dict[str, Any]:
        return copy.deepcopy({
            "state_revision": self.state_revision,
            "current_stages": self.current_stages,
            "file_overrides": self.file_overrides,
            "observations": self.observations,
        })

    def restore(self, snap: dict[str, Any]) -> None:
        self.state_revision = int(snap["state_revision"])
        self.current_stages = copy.deepcopy(snap["current_stages"])
        self.file_overrides = copy.deepcopy(snap["file_overrides"])
        self.observations = copy.deepcopy(snap["observations"])

    def apply_patch(self, scope: str, patch: dict[str, Any] | None) -> bool:
        """Apply an observation_patch from a fired io_rule; bumps state_revision on any change."""
        if not patch:
            return False
        changed = False
        new_stage = patch.get("stage")
        if isinstance(new_stage, str) and new_stage:
            vobs = self.script["tasks"][scope].get("virtual_observations") or {}
            if new_stage in vobs and self.current_stages.get(scope) != new_stage:
                self.current_stages[scope] = new_stage
                changed = True
        files_patch = patch.get("files") or patch.get("files_patch")
        if isinstance(files_patch, dict) and files_patch:
            target = self.file_overrides.setdefault(scope, {})
            for rel, val in files_patch.items():
                norm = _normalize_rel(rel)
                if val is None:
                    if norm in target:
                        del target[norm]
                        changed = True
                elif target.get(norm) != val:
                    target[norm] = copy.deepcopy(val)
                    changed = True
        if changed:
            self.state_revision += 1
        return changed

    def _effective_files(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for scope, spec in self.script["tasks"].items():
            vobs = spec.get("virtual_observations") or {}
            stage = self.current_stages.get(scope, "initial")
            # Overlay initial -> current_stage -> dynamic overrides
            for st in ("initial", stage):
                entry = vobs.get(st) or {}
                for rel, val in (entry.get("files") or {}).items():
                    merged[_normalize_rel(rel)] = val
            for rel, val in (self.file_overrides.get(scope) or {}).items():
                merged[_normalize_rel(rel)] = val
        return merged

    def describe(self) -> dict[str, Any]:
        return {
            self.resource_name: {
                "path_style": "relative to this task resource",
                "read_only": True,
                "tools": [
                    "observe_list",
                    "observe_file",
                    "observe_spreadsheet",
                    "observe_document",
                ],
            }
        }

    def change_fingerprint(self) -> str:
        return _digest({
            "rev": self.state_revision,
            "stages": self.current_stages,
            "files": self._effective_files(),
        })

    def read(self, name: str, arguments: dict[str, Any], *, virtual_time: float = 0.0) -> dict[str, Any]:
        if name not in ("observe_list", "observe_file", "observe_spreadsheet", "observe_document"):
            raise ValueError(f"Unsupported observer tool: {name!r}")
        if not isinstance(arguments, dict):
            raise ValueError("Observer arguments must be an object")
        resource = arguments.get("resource") or self.resource_name
        rel = _normalize_rel(arguments.get("path", ""))
        files = self._effective_files()
        revision = self.state_revision

        if name == "observe_list":
            entries: set[str] = set()
            prefix = (rel + "/") if rel else ""
            for fpath in files:
                if not fpath:
                    continue
                if prefix:
                    if not fpath.startswith(prefix):
                        continue
                    rem = fpath[len(prefix):]
                else:
                    rem = fpath
                if rem:
                    entries.add(rem.split("/", 1)[0])
            exists = (rel == "") or bool(entries)
            claim = {"exists": exists, "entries": sorted(entries)[:1000], "entry_limit": 1000}
        elif name == "observe_file":
            val = files.get(rel)
            if val is None:
                claim = {"exists": False}
            else:
                text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, indent=2)
                raw = text.encode("utf-8")
                offset = int(arguments.get("offset", 0) or 0)
                if offset < 0 or offset > len(raw):
                    raise ValueError(f"Invalid file offset {offset} for size {len(raw)}")
                chunk = raw[offset : offset + 24000]
                claim = {
                    "exists": True,
                    "text": chunk.decode("utf-8", errors="replace"),
                    "offset": offset,
                    "bytes_read": len(chunk),
                    "total_bytes": len(raw),
                    "excerpt_sha256": hashlib.sha256(chunk).hexdigest(),
                    "mtime_ns": int(virtual_time * 1e9),
                }
        elif name == "observe_spreadsheet":
            val = files.get(rel)
            if val is None:
                claim = {"exists": False}
            else:
                row_offset = int(arguments.get("row_offset", 0) or 0)
                max_rows = int(arguments.get("max_rows", 50) or 50)
                if isinstance(val, dict) and "sheets" in val:
                    sheets = val["sheets"]
                    sheet_names = list(sheets.keys())
                    sheet_name = arguments.get("sheet") or (sheet_names[0] if sheet_names else "Sheet1")
                    rows_data = sheets.get(sheet_name, [])
                else:
                    sheet_names = ["Sheet1"]
                    sheet_name = arguments.get("sheet") or "Sheet1"
                    text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                    rows_data = [[line] for line in text.splitlines()]
                sliced = rows_data[row_offset : row_offset + max_rows]
                raw = json.dumps(sliced, ensure_ascii=False).encode("utf-8")
                claim = {
                    "exists": True,
                    "sheet_names": sheet_names,
                    "sheet": sheet_name,
                    "row_offset": row_offset,
                    "total_rows": len(rows_data),
                    "rows": sliced,
                    "truncated": (row_offset + len(sliced)) < len(rows_data),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
        else:  # observe_document
            val = files.get(rel)
            if val is None:
                claim = {"exists": False}
            else:
                block_offset = int(arguments.get("block_offset", 0) or 0)
                max_blocks = int(arguments.get("max_blocks", 50) or 50)
                if isinstance(val, dict) and "blocks" in val:
                    blocks = val["blocks"]
                else:
                    text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                    blocks = [{"type": "paragraph", "text": line} for line in text.splitlines() if line.strip()]
                sliced = blocks[block_offset : block_offset + max_blocks]
                raw = json.dumps(sliced, ensure_ascii=False).encode("utf-8")
                claim = {
                    "exists": True,
                    "block_offset": block_offset,
                    "total_blocks": len(blocks),
                    "blocks": sliced,
                    "truncated": (block_offset + len(sliced)) < len(blocks),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }

        obs = {
            "observation_id": "obs-" + _digest([resource, rel, virtual_time, revision, claim])[:24],
            "actor": "simulator_observer",
            "observed_at": virtual_time,
            "state_revision": revision,
            "path_or_resource": f"{resource}:{rel}",
            "claim": claim,
        }
        self.observations.append(obs)
        return obs
