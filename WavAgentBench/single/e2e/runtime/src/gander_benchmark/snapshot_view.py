"""Resolve a published text snapshot while keeping the captured evidence addressable."""
from pathlib import Path


def history_evidence_file(sample, name):
    """Private pre-cleanup input for native control restoration and historical proof checks."""
    sample = Path(sample).resolve()
    if sample.parent.parent.name == "single_turn" and sample.parent.parent.parent.name == "data":
        root = sample.parents[3]
        archived = (root / "paper-benchamark/single_turn_history_cleanup_20261203/before"
                    / sample.relative_to(root) / name)
        if archived.is_file():
            return archived
    return sample / name


def snapshot_file(sample, name, *, recorded_only=False):
    sample = Path(sample)
    if not recorded_only:
        view = sample / "chitchat"
        if (view / "insertions.json").is_file() and name in {
            "history.json", "frontend_input.gander.json", "public_history.json", "current_backend_input.json"
        }:
            return view / name
    return sample / name


def require_chitchat_audio(sample, history, audio):
    if any(event.get("origin") == "simulated_chitchat" and event["id"] not in audio for event in history):
        raise ValueError(
            f"{Path(sample).name}: simulated chitchat has text only; its audio is pending TTS. "
            "Use the text snapshot, or request recorded_only=True for the original audio protocol."
        )
