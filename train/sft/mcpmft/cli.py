"""CLI entrypoint for `mcpmft` SFT training (`python -m mcpmft.cli train ...`)."""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import yaml


def _expand_env(obj):
    if isinstance(obj, dict):
        return {k: _expand_env(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env(x) for x in obj]
    if isinstance(obj, str) and "${" in obj:
        # Support ${VAR:-default} syntax in YAML configs
        import re

        def _repl(m: re.Match[str]) -> str:
            var, default = m.group(1), m.group(2)
            return os.environ.get(var) or (default if default is not None else "")

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", _repl, obj)
    return obj


def _build_resolved_config(
    config_paths: list[str],
    train_data_path: str | None,
    output_dir: str | None,
) -> Path:
    merged: dict = {}
    for cp in config_paths:
        doc = yaml.safe_load(Path(cp).read_text(encoding="utf-8")) or {}
        if not isinstance(doc, dict):
            raise ValueError(f"Expected YAML mapping in {cp}")
        for sec, val in doc.items():
            if isinstance(val, dict) and isinstance(merged.get(sec), dict):
                merged[sec].update(val)
            else:
                merged[sec] = val

    merged = _expand_env(merged)
    # Normalize convenience keys if placed under `data:` instead of `path:`
    data_sec = merged.setdefault("data", {})
    if "paradigm" in data_sec:
        merged.setdefault("path", {}).setdefault("paradigm", data_sec.pop("paradigm"))
    if train_data_path:
        data_sec["manifest_paths"] = [str(Path(train_data_path).resolve())]
    if output_dir:
        merged.setdefault("train", {})["output_dir"] = str(Path(output_dir).resolve())

    out_parent = Path(output_dir).resolve() if output_dir else Path(tempfile.gettempdir())
    out_parent.mkdir(parents=True, exist_ok=True)
    resolved_path = out_parent / "resolved_sft_config.yaml"
    resolved_path.write_text(yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")
    return resolved_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mcpmft.cli",
        description="Chronicle Stage 1 & Stage 2 SFT CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Run distributed SFT via mcpmft.train.main.")
    train_p.add_argument("--config", action="append", required=True, help="Path(s) to YAML config.")
    train_p.add_argument("--train-data-path", default=None, help="Materialized JSONL manifest path.")
    train_p.add_argument("--output-dir", default=None, help="Output checkpoint directory.")
    train_p.add_argument("--dry-run", action="store_true", help="Validate config and exit without training.")

    launch_p = sub.add_parser("launch", help="Multi-node launcher via mcpmft.launch.")
    launch_p.add_argument("--config", action="append", required=True, help="Path(s) to YAML config.")

    args, extra = parser.parse_known_args(argv)

    if args.command == "launch":
        from mcpmft.launch import main as launch_main

        launch_argv = []
        for cp in args.config:
            launch_argv.extend(["--config", cp])
        launch_argv.extend(extra)
        launch_main(launch_argv)
        return

    resolved = _build_resolved_config(args.config, args.train_data_path, args.output_dir)
    forward_argv = ["--config", str(resolved), *extra]
    if args.dry_run:
        from mcpmft.args import parse_project_config

        cfg = parse_project_config(forward_argv)
        print(
            f"[mcpmft.cli] Dry-run config valid: model={cfg.model.model_name_or_path}, "
            f"paradigm={cfg.path.paradigm}, manifests={cfg.data.manifest_paths}, "
            f"output_dir={cfg.train.output_dir}"
        )
        return

    from mcpmft.train.main import main as train_main

    train_main(forward_argv)


if __name__ == "__main__":
    main()
