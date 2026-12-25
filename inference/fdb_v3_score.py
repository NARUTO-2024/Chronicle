#!/usr/bin/env python3
"""Score FDB v3 evaluation_entries.json using unmodified upstream evaluators
(evaluate_tool_calls.py, evaluate_pass_rate.py, analyze_tool_latency.py) with
Qwen3.8-Max (enable_thinking=False) as LLM judge, plus aggregate Thinker speed stats.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(".")
FDB_V3_ROOT = Path(".")
MAAS_KEY_PATH = Path(".")
MAAS_KEY_FALLBACK_PATH = Path(".")
CHRONICLE_BASE_URL = "https://api.example.com/v1"


def atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_upstream(name: str):
    path = FDB_V3_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"fdb_upstream_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class MaasJudgeClient:
    def __init__(self, output_dir: Path, model: str = "qwen3.8-max") -> None:
        from openai import OpenAI
        self._keys = [p.read_text(encoding="utf-8").strip() for p in (MAAS_KEY_PATH, MAAS_KEY_FALLBACK_PATH) if p.is_file()]
        self._key_idx = 0
        self.client = OpenAI(api_key=self._keys[0], base_url=CHRONICLE_BASE_URL, timeout=120.0, max_retries=4)
        self.model = model
        self.output_dir = output_dir
        self.cache_dir = output_dir / "judge_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.failures: list[dict] = []
        self.lock = threading.Lock()
        self.request_locks: dict[str, threading.Lock] = {}
        self.count = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    @staticmethod
    def _clean_json(text: str) -> str:
        t = (text or "").strip()
        if t.startswith("```"):
            lines = t.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            t = "\n".join(lines).strip()
        return t

    @classmethod
    def validate(cls, response) -> None:
        content = response.choices[0].message.content or ""
        val = json.loads(cls._clean_json(content))
        if "filler_sentence" in val:
            if not all(isinstance(val.get(k), str) for k in ("filler_sentence", "key_info_sentence")):
                raise ValueError("Missing latency text fields")
        elif not isinstance(val.get("correct"), bool) or not isinstance(val.get("explanation"), str):
            raise ValueError("Missing correct/explanation fields")

    def create(self, **kwargs):
        from openai.types.chat import ChatCompletion

        req_kwargs = dict(kwargs)
        req_kwargs["model"] = self.model
        req_kwargs["extra_body"] = {"enable_thinking": False}
        req_kwargs["max_tokens"] = max(int(req_kwargs.get("max_tokens") or 512), 512)
        sig = hashlib.sha256(json.dumps(req_kwargs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.lock:
            self.count += 1
            num = self.count
            rlock = self.request_locks.setdefault(sig, threading.Lock())
        try:
            with rlock, (self.cache_dir / f"{sig}.lock").open("a") as lf:
                fcntl.flock(lf, fcntl.LOCK_EX)
                cached = self.cache_dir / f"{sig}.json"
                if cached.is_file():
                    resp = ChatCompletion.model_validate(json.loads(cached.read_text(encoding="utf-8"))["response"])
                else:
                    last_err = None
                    resp = None
                    for attempt in range(4):
                        try:
                            resp = self.client.chat.completions.create(**req_kwargs)
                            self.validate(resp)
                            break
                        except Exception as exc:
                            last_err = exc
                            msg = str(exc).lower()
                            if any(tok in msg for tok in ("401", "402", "403", "429", "quota", "insufficient", "limit")) and self._key_idx + 1 < len(self._keys):
                                from openai import OpenAI
                                self._key_idx += 1
                                self.client = OpenAI(api_key=self._keys[self._key_idx], base_url=CHRONICLE_BASE_URL, timeout=120.0, max_retries=4)
                                print(f"[fdb_score] Switched to fallback MaaS key #{self._key_idx}", flush=True)
                            time.sleep(2 ** attempt)
                    if resp is None or last_err is not None and not cached.is_file():
                        # If succeeded on retry, last_err might be from earlier attempt; re-validate
                        self.validate(resp)
                    atomic_json(cached, {"request": req_kwargs, "response": resp.model_dump()})
            self.validate(resp)
            return resp
        except Exception as exc:
            with self.lock:
                self.failures.append({"num": num, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
            raise

    def assert_healthy(self) -> None:
        if self.failures:
            atomic_json(self.output_dir / "judge_failures.json", self.failures)
            raise RuntimeError(f"Judge had {len(self.failures)} failures")

    def close(self) -> None:
        self.client.close()


def aggregate_thinker_speed(entries: list[dict]) -> dict:
    means = [e["speed"]["mean_unit_ms"] for e in entries if (e.get("speed") or {}).get("mean_unit_ms") is not None]
    p50s = [e["speed"]["p50_unit_ms"] for e in entries if (e.get("speed") or {}).get("p50_unit_ms") is not None]
    p95s = [e["speed"]["p95_unit_ms"] for e in entries if (e.get("speed") or {}).get("p95_unit_ms") is not None]
    maxs = [e["speed"]["max_unit_ms"] for e in entries if (e.get("speed") or {}).get("max_unit_ms") is not None]
    qdelays = [e["speed"]["max_queue_delay_ms"] for e in entries if (e.get("speed") or {}).get("max_queue_delay_ms") is not None]
    total_units = sum((e.get("speed") or {}).get("units", 0) for e in entries)
    return {
        "samples": len(means),
        "total_units": total_units,
        "avg_mean_unit_ms": round(sum(means) / len(means), 2) if means else None,
        "avg_p50_unit_ms": round(sum(p50s) / len(p50s), 2) if p50s else None,
        "avg_p95_unit_ms": round(sum(p95s) / len(p95s), 2) if p95s else None,
        "worst_unit_ms": max(maxs) if maxs else None,
        "avg_rtf": round((sum(means) / len(means)) / 1000.0, 4) if means else None,
        "max_queue_delay_ms": max(qdelays) if qdelays else None,
        "routed_to_task_tool_samples": sum(1 for e in entries if e.get("routed_to_task_tool")),
        "calls_dropped_total": sum(int(e.get("n_calls_dropped") or 0) for e in entries),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage-dir", default=str(ROOT / "stage1_fdb_v3"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()

    stage_dir = Path(args.stage_dir)
    entries = json.loads((stage_dir / "evaluation_entries.json").read_text(encoding="utf-8"))
    if len(entries) != 100 and not args.allow_partial:
        raise RuntimeError(f"Expected 100 entries, got {len(entries)}")

    score_dir = stage_dir / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)

    continuous = load_upstream("evaluate_tool_calls")
    strict = load_upstream("evaluate_pass_rate")
    latency = load_upstream("analyze_tool_latency")
    client = MaasJudgeClient(score_dir)
    continuous._openai_client = strict._openai_client = client

    try:
        def score_one(entry: dict) -> dict:
            kw = dict(transcript=entry["transcript"], result_data=entry["result_data"], use_llm=True)
            cont = continuous.evaluate_scenario(entry["scenario"], entry["calls"], **kw)
            pas = strict.evaluate_scenario_pass(entry["scenario"], entry["calls"], **kw)
            tim = latency.compute_latencies(entry["result_data"], client)
            if tim is not None:
                tim["sample_id"] = entry["sample_id"]
            atomic_json(
                score_dir / "per_recording" / f"{entry['sample_id']}.json",
                {"sample_id": entry["sample_id"], "continuous": cont, "strict_pass": pas, "timing": tim},
            )
            return tim

        print(f"[fdb_score] Scoring {len(entries)} entries with qwen3.8-max (workers={args.workers})...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            timings = [t for t in pool.map(score_one, entries) if t is not None]
        client.assert_healthy()

        bench = {"benchmark_name": "In-the-Wild Speech & Multi-Step Tool Calling", "scenarios": [e["scenario"] for e in entries]}
        cont_report = continuous.evaluate_all_v2(bench, entries, use_llm=True)
        pass_report = strict.evaluate_all_pass_rate(bench, entries, use_llm=True)
        timing_report = latency.aggregate_stats(timings)
        client.assert_healthy()

        report = {
            "status": "completed",
            "sample_count": len(entries),
            "judge_model": client.model,
            "asr_model": "Qwen3-ASR-1.7B+Qwen3-ForcedAligner-0.6B",
            "thinker_speed": aggregate_thinker_speed(entries),
            "continuous": cont_report,
            "strict_pass": pass_report,
            "timing": timing_report,
        }
        atomic_json(score_dir / "metrics.json", report)
        summary = {
            "sample_count": len(entries),
            "turn_taking": cont_report["turn_taking"],
            "by_metric": cont_report["by_metric"],
            "strict_pass_rate": pass_report["overall_pass_rate"],
            "latency_eval": cont_report["latency"],
            "fine_timing": timing_report,
            "thinker_speed": report["thinker_speed"],
        }
        atomic_json(score_dir / "summary.json", summary)
        print("FDB_V3_SCORE_SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
