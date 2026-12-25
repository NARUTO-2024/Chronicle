"""Direct HuggingFace Parquet shard loader for Chronicle Stage 1 & Stage 2 SFT."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Any

import pyarrow.parquet as pq


def iter_parquet_records(data_dir: str | Path) -> Iterator[dict[str, Any]]:
    """Yield decoded training records from all Parquet shards under `data_dir`."""
    root = Path(data_dir)
    shards = sorted(root.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found under {root}")
    for shard in shards:
        table = pq.read_table(shard)
        col_names = set(table.column_names)
        if "record_json" in col_names:
            for raw in table["record_json"].to_pylist():
                yield json.loads(raw)
        else:
            for row in table.to_pylist():
                yield row


def export_parquet_to_jsonl(data_dir: str | Path, out_jsonl: str | Path) -> int:
    """Materialize Parquet shards to a single JSONL file for `mcpmft`."""
    out_p = Path(out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_p.open("w", encoding="utf-8") as f:
        for rec in iter_parquet_records(data_dir):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count
