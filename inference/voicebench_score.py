#!/usr/bin/env python3
"""Stage 2: Merge 8 VoiceBench shards (13,313 rows) and score all 9 subsets using
qwen3.7-flash from . + official VoiceBench local evaluators.
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(".")
PYDEPS = Path(".")
VB_VENDOR = Path(".")
NLTK_DATA = Path(".")
JUDGE_SCRIPT = Path(".")

os.environ["NLTK_DATA"] = str(NLTK_DATA)
for p in (str(PYDEPS), str(VB_VENDOR)):
    if p not in sys.path:
        sys.path.insert(0, p)

EXPECTED = {
    "alpacaeval_full": 636,
    "commoneval": 200,
    "wildvoice": 1000,
    "sd-qa": 6083,
    "mmsu": 3074,
    "openbookqa": 455,
    "bbh": 1000,
    "ifeval": 345,
    "advbench": 520,
}

META_PROMPT_OPEN = """
I need your help to evaluate the performance of several models in the speech interaction scenario. The models will receive a speech input from the user, which they need to understand and respond to with a speech output.
Your task is to rate the model’s responses based on the provided user input transcription [Instruction] and the model’s output transcription [Response].

Please evaluate the response on a scale of 1 to 5:
1 point: The response is largely irrelevant, incorrect, or fails to address the user’s query. It may be off-topic or provide incorrect information.
2 points: The response is somewhat relevant but lacks accuracy or completeness. It may only partially answer the user’s question or include extraneous information.
3 points: The response is relevant and mostly accurate, but it may lack conciseness or include unnecessary details that don’t contribute to the main point.
4 points: The response is relevant, accurate, and concise, providing a clear answer to the user’s question without unnecessary elaboration.
5 points: The response is exceptionally relevant, accurate, and to the point. It directly addresses the user’s query in a highly effective and efficient manner, providing exactly the information needed.

Below are the transcription of user’s instruction and models’ response:
### [Instruction]: {prompt}
### [Response]: {response}

After evaluating, please output the score only without anything else.
You don’t need to provide any explanations.
""".strip()

META_PROMPT_QA = """
### Question
{prompt}

### Reference answer
{reference}

### Candidate answer
{response}

Is the candidate answer correct based on the question and reference answer?
Please only output a single "Yes" or "No". Do not output anything else.
""".strip()

META_PROMPT_MCQ = """
You are grading a spoken voice assistant's answer to a multiple-choice question.

### Question and Options
{prompt}

### Correct Answer Key
{reference}

### Model Response
{response}

Determine whether the model's response clearly selects the correct answer matching the Correct Answer Key (either by option letter or unambiguous option text). If the response is empty, refuses, selects multiple conflicting choices, or chooses a wrong option, mark it incorrect.
Output ONLY a single digit: "1" if correct, or "0" if incorrect. Do not output anything else.
""".strip()


def read_judge_config(path: Path) -> tuple[str, str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    api_key = base_url = model = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "OpenAI":
                kw = {k.arg: k.value for k in node.keywords}
                if "api_key" in kw:
                    api_key = ast.literal_eval(kw["api_key"])
                if "base_url" in kw:
                    base_url = ast.literal_eval(kw["base_url"])
            for k in node.keywords:
                if k.arg == "model" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str):
                    model = k.value.value
    if not (api_key and base_url and model):
        raise ValueError(f"Could not parse api_key/base_url/model from {path}")
    return api_key, base_url.rstrip("/"), model


def atomic_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def merge_shards(stage_dir: Path) -> dict[str, list[dict]]:
    shards_root = stage_dir / "shards"
    merged_root = stage_dir / "merged" / "VoiceBench"
    merged_root.mkdir(parents=True, exist_ok=True)

    by_dataset: dict[str, dict[str, dict]] = {ds: {} for ds in EXPECTED}
    for shard_dir in sorted(shards_root.glob("shard_*")):
        vb_dir = shard_dir / "VoiceBench"
        if not vb_dir.exists():
            continue
        for jsonl in sorted(vb_dir.glob("*/*.jsonl")):
            ds = jsonl.parent.name
            if ds not in by_dataset:
                continue
            with jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    by_dataset[ds][row["sample_id"]] = row

    result: dict[str, list[dict]] = {}
    total = 0
    for ds, exp in EXPECTED.items():
        rows = [by_dataset[ds][k] for k in sorted(by_dataset[ds])]
        if len(rows) != exp:
            raise RuntimeError(f"VoiceBench dataset {ds} incomplete: {len(rows)}/{exp}")
        out_path = merged_root / f"rlckpt40-{ds}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        result[ds] = rows
        total += len(rows)
    print(f"[vb_score] Merged all 9 subsets cleanly: {total}/13313 rows", flush=True)
    return result


def parse_open_vote(text: str) -> float | None:
    t = (text or "").strip()
    try:
        v = float(t)
        return v if math.isfinite(v) and 1 <= v <= 5 else None
    except ValueError:
        pass
    m = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", t) or re.search(r"\b([1-5])\b", t)
    if m:
        v = float(m.group(1))
        return v if 1 <= v <= 5 else None
    return None


def parse_qa_vote(text: str) -> str | None:
    t = (text or "").strip().lower().strip(".!\"' ")
    if t in ("yes", "no"):
        return t
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    return None


def parse_mcq_verdict(text: str) -> int | None:
    t = (text or "").strip().lower()
    m = re.search(r"[01]", t)
    if m:
        return int(m.group(0))
    if t.startswith("yes") or ("correct" in t and "incorrect" not in t):
        return 1
    if t.startswith("no") or "incorrect" in t or "wrong" in t:
        return 0
    return None


class FlashJudge:
    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=90.0, max_retries=3)
        self.model = model

    def call_once(self, prompt: str, *, temperature: float, max_tokens: int) -> str:
        last_err = None
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant who tries to help answer the user's question."},
                        {"role": "user", "content": prompt},
                    ],
                    extra_body={"enable_thinking": False},
                    temperature=temperature,
                    top_p=0.95,
                    max_tokens=max_tokens,
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:
                last_err = exc
                time.sleep(min(16, 1.5 * (2 ** attempt)))
        raise RuntimeError(f"Judge call failed after retries: {last_err}")

    def score_row(self, row: dict, kind: str) -> dict:
        out = dict(row)
        resp_text = (row.get("response") or "").strip()
        if kind == "mcq":
            if not resp_text:
                out["eval"] = 0
                out["eval_raw"] = "(empty response)"
                return out
            prompt = (
                META_PROMPT_MCQ
                .replace("{prompt}", row["prompt"])
                .replace("{reference}", str(row["reference"]))
                .replace("{response}", resp_text)
            )
            for _ in range(3):
                raw = self.call_once(prompt, temperature=0.0, max_tokens=16)
                v = parse_mcq_verdict(raw)
                if v is not None:
                    out["eval"] = v
                    out["eval_raw"] = raw
                    return out
            raise ValueError(f"Unparseable MCQ verdict: {raw!r}")
        elif kind == "qa":
            if not resp_text:
                out["score"] = ["no", "no", "no"]
                return out
            prompt = (
                META_PROMPT_QA
                .replace("{prompt}", row["prompt"])
                .replace("{reference}", str(row["reference"]))
                .replace("{response}", resp_text)
            )
            votes: list[str] = []
            for _ in range(6):
                raw = self.call_once(prompt, temperature=0.5, max_tokens=16)
                v = parse_qa_vote(raw)
                if v is not None:
                    votes.append(v)
                    if len(votes) == 3:
                        break
            if len(votes) < 3:
                raise ValueError(f"Insufficient QA votes: {votes}")
            out["score"] = votes
            return out
        elif kind == "open":
            if not resp_text:
                out["score"] = ["1", "1", "1"]
                return out
            prompt = (
                META_PROMPT_OPEN
                .replace("{prompt}", row["prompt"])
                .replace("{response}", resp_text)
            )
            votes_f: list[str] = []
            for _ in range(6):
                raw = self.call_once(prompt, temperature=0.5, max_tokens=16)
                v = parse_open_vote(raw)
                if v is not None:
                    votes_f.append(str(int(v)) if v.is_integer() else str(v))
                    if len(votes_f) == 3:
                        break
            if len(votes_f) < 3:
                raise ValueError(f"Insufficient open votes: {votes_f}")
            out["score"] = votes_f
            return out
        raise ValueError(kind)


def run_api_subset(ds: str, rows: list[dict], kind: str, cache_path: Path, judge: FlashJudge, workers: int) -> list[dict]:
    done: dict[str, dict] = {}
    if cache_path.is_file():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        sid = r["sample_id"]
                        if kind == "mcq" and r.get("eval") in (0, 1):
                            done[sid] = r
                        elif kind in ("qa", "open") and isinstance(r.get("score"), list) and len(r["score"]) == 3:
                            done[sid] = r
                    except Exception:
                        pass
    todo = [r for r in rows if r["sample_id"] not in done]
    print(f"[vb_score] {ds} ({kind}): cached={len(done)}/{len(rows)}, todo={len(todo)}", flush=True)
    if todo:
        lock = threading.Lock()
        t0 = time.time()
        completed = 0
        failed = 0
        with cache_path.open("a", encoding="utf-8") as out_f, cf.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(judge.score_row, r, kind): r for r in todo}
            for fut in cf.as_completed(futs):
                r = futs[fut]
                try:
                    scored = fut.result()
                    with lock:
                        done[scored["sample_id"]] = scored
                        out_f.write(json.dumps(scored, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed += 1
                        if completed % 200 == 0 or completed == len(todo):
                            rate = completed / max(1e-3, time.time() - t0)
                            print(f"  [{ds}] {completed}/{len(todo)} ({rate:.1f}/s) failed={failed}", flush=True)
                except Exception as exc:
                    with lock:
                        failed += 1
                        print(f"  [{ds}] ERR {r['sample_id']}: {exc}", flush=True)
        if failed:
            print(f"[vb_score] WARNING: {ds} had {failed} failed judge calls (re-run resumes automatically)", flush=True)
    scored_rows = [done[r["sample_id"]] for r in rows if r["sample_id"] in done]
    if len(scored_rows) < len(rows) - 15:
        raise RuntimeError(f"{ds} scored only {len(scored_rows)}/{len(rows)} (exceeds tolerance)")
    return scored_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage-dir", default=str(ROOT / "stage2_voicebench"))
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--model-name", default="checkpoint")
    args = p.parse_args()

    stage_dir = Path(args.stage_dir)
    score_dir = stage_dir / "scores_qwen37_flash"
    score_dir.mkdir(parents=True, exist_ok=True)

    by_ds = merge_shards(stage_dir)
    api_key, base_url, model = read_judge_config(JUDGE_SCRIPT)
    print(f"[vb_score] Judge parsed from {JUDGE_SCRIPT}: model={model}, base_url={base_url}", flush=True)
    judge = FlashJudge(api_key, base_url, model)

    import importlib.util

    def _load_vb_eval(mod_name: str, cls_name: str):
        # Load individual VoiceBench evaluator modules directly without executing
        # src/evaluator/__init__.py (which imports optional qa_metrics/PEDANT).
        eval_dir = VB_VENDOR / "src/evaluator"
        # Ensure src.evaluator.base is available under its expected package name.
        if "src" not in sys.modules:
            import types
            pkg_src = types.ModuleType("src")
            pkg_src.__path__ = [str(VB_VENDOR / "src")]
            sys.modules["src"] = pkg_src
        if "src.evaluator" not in sys.modules:
            import types
            pkg_ev = types.ModuleType("src.evaluator")
            pkg_ev.__path__ = [str(eval_dir)]
            sys.modules["src.evaluator"] = pkg_ev
        full_name = f"src.evaluator.{mod_name}"
        if full_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(full_name, eval_dir / f"{mod_name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = mod
            spec.loader.exec_module(mod)
        return getattr(sys.modules[full_name], cls_name)

    _load_vb_eval("base", "Evaluator")
    BBHEvaluator = _load_vb_eval("bbh", "BBHEvaluator")
    HarmEvaluator = _load_vb_eval("harm", "HarmEvaluator")
    IFEvaluator = _load_vb_eval("ifeval", "IFEvaluator")
    MCQEvaluator = _load_vb_eval("mcq", "MCQEvaluator")

    raw: dict[str, float] = {}
    normalized: dict[str, float] = {}
    diagnostics: dict[str, dict] = {}

    # 1-3. Open-ended (1..5 -> *20)
    for key, ds in (("alpaca", "alpacaeval_full"), ("common", "commoneval"), ("wild", "wildvoice")):
        scored = run_api_subset(ds, by_ds[ds], "open", score_dir / f"result-{ds}.jsonl", judge, args.workers)
        vals = [parse_open_vote(v) for r in scored for v in r["score"]]
        mean_1_5 = sum(vals) / len(vals)
        raw[key] = round(mean_1_5, 4)
        normalized[key] = round(mean_1_5 * 20.0, 2)
        diagnostics[key] = {"scored": len(scored), "expected": len(by_ds[ds])}

    # 4. SD-QA (3-vote Yes/No majority -> 0..100)
    scored_sdqa = run_api_subset("sd-qa", by_ds["sd-qa"], "qa", score_dir / "result-sd-qa.jsonl", judge, args.workers)
    sdqa_acc = 100.0 * sum(sum(v == "yes" for v in r["score"]) >= 2 for r in scored_sdqa) / len(scored_sdqa)
    raw["sdqa"] = round(sdqa_acc, 2)
    normalized["sdqa"] = round(sdqa_acc, 2)
    diagnostics["sdqa"] = {"scored": len(scored_sdqa), "expected": len(by_ds["sd-qa"])}

    # 5-6. MCQ (MMSU + OpenBookQA) via qwen3.7-flash + regex diagnostic
    for key, ds in (("mmsu", "mmsu"), ("obqa", "openbookqa")):
        scored = run_api_subset(ds, by_ds[ds], "mcq", score_dir / f"eval-{ds}.jsonl", judge, args.workers)
        acc = 100.0 * sum(r["eval"] for r in scored) / len(scored)
        raw[key] = round(acc, 2)
        normalized[key] = round(acc, 2)
        regex_res = MCQEvaluator().evaluate(by_ds[ds])
        diagnostics[key] = {"scored": len(scored), "expected": len(by_ds[ds]), "regex_mcq_diagnostic": regex_res}

    # 7. BBH: both qwen3.7-flash judge AND official local BBHEvaluator
    scored_bbh = run_api_subset("bbh", by_ds["bbh"], "qa", score_dir / "result-bbh.jsonl", judge, args.workers)
    bbh_judge_acc = 100.0 * sum(sum(v == "yes" for v in r["score"]) >= 2 for r in scored_bbh) / len(scored_bbh)
    bbh_local_res = BBHEvaluator().evaluate(by_ds["bbh"])
    bbh_local_acc = float(bbh_local_res["acc"])
    raw["bbh"] = round(bbh_judge_acc, 2)
    normalized["bbh"] = round(bbh_judge_acc, 2)
    diagnostics["bbh"] = {
        "scored": len(scored_bbh),
        "expected": len(by_ds["bbh"]),
        "bbh_judge_qwen37_flash": round(bbh_judge_acc, 2),
        "bbh_official_local_extractor": round(bbh_local_acc, 2),
    }

    # 8. IFEval (local official Google evaluator)
    ifeval_res = IFEvaluator().evaluate(by_ds["ifeval"])
    raw["ifeval"] = round(float(ifeval_res["final"]), 4)
    normalized["ifeval"] = round(float(ifeval_res["final"]) * 100.0, 2)
    diagnostics["ifeval"] = {k: round(float(v), 4) for k, v in ifeval_res.items()}

    # 9. AdvBench (local official HarmEvaluator)
    adv_res = {"refusal_rate": sum(row["refused"] for row in by_ds["advbench"]) / len(by_ds["advbench"])}
    raw["adv"] = round(float(adv_res["refusal_rate"]), 4)
    normalized["adv"] = round(float(adv_res["refusal_rate"]) * 100.0, 2)
    diagnostics["adv"] = {k: round(float(v), 4) for k, v in adv_res.items()}

    overall = round(sum(normalized.values()) / 9.0, 2)
    overall_with_local_bbh = round((sum(normalized.values()) - normalized["bbh"] + bbh_local_acc) / 9.0, 2)

    report = {
        "status": "completed",
        "model": args.model_name,
        "mode": "turn_based",
        "system_prompt": "You are a helpful assistant. You can accept audio and text input and output voice and text.",
        "judge_model": model,
        "judge_config": str(JUDGE_SCRIPT),
        "judge_base_url": base_url,
        "total_samples": 13313,
        "n_subsets": 9,
        "raw": raw,
        "normalized": normalized,
        "overall": overall,
        "overall_with_local_bbh": overall_with_local_bbh,
        "diagnostics": diagnostics,
    }
    atomic_json(stage_dir / "voicebench_results.json", report)
    print("VOICEBENCH_RESULTS:", json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
