"""Verify evaluator-only rubric revisions without changing collection evidence."""
from pathlib import Path

from .data import read, sha

MANIFEST = "provenance/checklist_revision.immediate_ack_20261116.json"
POLICY = "query-reason-immediate-ack-v1"


def verifies_checklist_revision(root, folder, original_sha):
    root, folder = Path(root).resolve(), Path(folder).resolve()
    manifest = root / MANIFEST
    if not manifest.is_file() or not folder.is_relative_to(root):
        return False
    record = read(manifest)
    row = record.get("samples", {}).get(str(folder.relative_to(root)))
    if record.get("policy") != POLICY or not row or row["before_sha256"] != original_sha:
        return False
    backup = (root / row["backup"]).resolve()
    retained = root / "paper-benchamark/single_scoring_revision_20261116/before"
    if not backup.is_relative_to(retained.resolve()) or not backup.is_file():
        return False
    current = folder / "checklist.json"
    if sha(backup) != original_sha or sha(current) != row["after_sha256"]:
        return False
    before, after = read(backup), read(current)
    if after.get("current_step_policy", {}).get("version") != POLICY:
        return False
    # Scoring changes never alter backend action/argument requirements.
    old_tools = [x for x in before["checklist"] if x["id"].startswith("backend_")]
    new_tools = [x for x in after["checklist"] if x["id"].startswith("backend_")]
    return old_tools == new_tools
