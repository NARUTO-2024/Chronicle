"""Read the released audio in its original public dialogue order."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_audio(sample_dir, *, verify_hashes=False):
    """Return ordered public utterances with local WAV paths for a snapshot.

    E2E samples generate new conversation at runtime and have no prerecorded
    reference audio. An empty list for those samples is intentional. The
    benchmark does not inject WAV files into a text-only frontend implicitly.
    """
    sample = Path(sample_dir).resolve()
    if not sample.is_dir() or not (sample / "sample.json").is_file():
        raise ValueError("Sample directory does not exist: " + str(sample))
    root = next((p for p in sample.parents if (p / "evaluation_contract.json").is_file()), None)
    if root is None:
        raise ValueError("Sample is not inside a benchmark release")
    index = json.loads((root / "audio/sample_index.json").read_text())
    entry = next((row for row in index["samples"] if row["sample_id"] == sample.name), None)
    if entry is None:
        if sample.parent.name == "end_to_end":
            return []
        raise ValueError("Snapshot has no released audio index: " + sample.name)
    if (root / entry["sample_path"]).resolve() != sample:
        raise ValueError("Audio sample index points to a different sample directory")
    records = {}
    with (root / "audio/utterances.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["sample_id"] == sample.name:
                if row["sample_path"] != entry["sample_path"] or row["utterance_id"] in records:
                    raise ValueError("Audio record has an inconsistent sample binding")
                records[row["utterance_id"]] = row
    ids = entry["ordered_utterance_ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(records):
        raise ValueError("Audio sample index does not match its utterance records")
    output = []
    for ident in entry["ordered_utterance_ids"]:
        row = records[ident]
        path = (root / row["audio_path"]).resolve()
        if not path.is_relative_to(root / "audio") or not path.is_file():
            raise ValueError("Audio path is missing or outside the release: " + ident)
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError("Audio transcript hash mismatch: " + ident)
        if verify_hashes and hashlib.sha256(path.read_bytes()).hexdigest() != row["audio_sha256"]:
            raise ValueError("WAV hash mismatch: " + ident)
        output.append({**row, "path": str(path)})
    return output
