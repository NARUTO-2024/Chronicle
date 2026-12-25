"""Materialize evaluator-only assets without running models or task containers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

FAMILIES = {
    "tau2-bench": "tau2",
    "ToolSandbox": "toolsandbox",
    "SWE-TaskFlow": "swe_taskflow",
    "SWE-bench/SWE-bench_Lite": "swe_bench_lite",
    "SWE-bench_Lite": "swe_bench_lite",
    "zlwang-cs/OfficeBench": "officebench",
    "OfficeBench": "officebench",
    "SWE-Together": "swe_together",
    "ByteDance-Seed/Multi-SWE-bench": "multi_swe_bench",
    "Multi-SWE-bench": "multi_swe_bench",
    "SWE-Interact": "swe_interact",
}
MECHANISMS = {
    "tau2": "Original evaluate_simulation: replay real messages/tool calls; original reward_basis, DB/device state, action, communicate and optional NL assertions.",
    "toolsandbox": "Original live scenario Evaluation.evaluate: complete state snapshots, milestone DAG, minefields and tool traces.",
    "swe_taskflow": "Original SWE-bench Pro V1 test preparation, per-instance run_script.sh/parser.py and original F2P/P2P test sets.",
    "swe_bench_lite": "Original eval_script and repository log parser, original FAIL_TO_PASS and PASS_TO_PASS sets.",
    "officebench": "Original OfficeBench evaluation.py functions on actual output files, all configured assertions must pass.",
    "swe_together": "Original frozen canonical_goals + Phase-2 agentic judge prompt, real workspace inspection and optional canonical tests; score >= 0.85.",
    "multi_swe_bench": "Original repository Instance test_patch_run/parse_log and Report generation with frozen upstream baseline results.",
    "swe_interact": "Original final-step verifier (including commit/handoff checks), unchanged canonical tests/rubrics and native reward artifact.",
}


def _write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _safe_relative(value: str) -> Path:
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise ValueError(f"Unsafe evaluator asset path: {value}")
    return Path(*p.parts)


def _root(source: dict) -> Path:
    explicit = source.get("_repository_root")
    if explicit:
        return Path(explicit)
    for candidate in [Path.cwd(), *Path(__file__).resolve().parents]:
        if (candidate / "multiturn_user_sim_bench").is_dir():
            return candidate
    raise FileNotFoundError("Source repository root required during compilation")


def _asset_bytes(asset, resolver, root):
    if "content" in asset:
        data = asset["content"].encode()
    elif resolver is not None:
        value = resolver(asset)
        data = value.read_bytes() if isinstance(value, Path) else value
        if isinstance(data, str):
            data = data.encode()
    else:
        p = Path(asset["path"])
        if not p.is_absolute():
            p = root / "dualbrain_coord_bench" / p
        data = p.read_bytes()
    expected = asset.get("sha256")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evaluator asset digest mismatch: {asset.get('path')}")
    return data


def compile_evaluation(source: dict, destination: Path, asset_resolver=None) -> dict:
    """Freeze one sample's actual native acceptance. No execution occurs here.

    ``source`` is the original_source.json object, not the rewritten script.
    Evaluator assets must never be mounted into either actor before collection ends.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    family = FAMILIES[source["benchmark"]]
    contract = source["evaluation_contract"]
    root = _root(source)
    assets = destination / "assets"
    assets.mkdir(exist_ok=True)
    manifest = []
    for asset in source.get("evaluation_assets", []):
        relative = asset.get("source_relative_path") or asset.get("relative_path") or asset["path"]
        if family == "swe_taskflow":
            relative = Path(relative).name
        target = assets / _safe_relative(relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = _asset_bytes(asset, asset_resolver, root)
        target.write_bytes(data)
        manifest.append({"path": str(target.relative_to(destination)), "sha256": hashlib.sha256(data).hexdigest()})
    _write_json(destination / "contract.json", contract)
    # These source fields are used only by the trusted structured engine.
    _write_json(destination / "source.json", {k: source[k] for k in
        ("id", "benchmark", "task_id", "original_task", "evaluation_contract", "environment", "preserved_source") if k in source})
    if family == "swe_bench_lite":
        (assets / "eval.sh").write_text(contract["eval_script"])
    if family == "officebench":
        # Imports in utils/evaluate.py require the original app file readers.
        office = root / "dualbrain_coord_bench/data/raw/officebench"
        shutil.copytree(office / "apps", assets / "apps", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        _write_json(assets / "acceptance.json", contract)
        (assets / "run_office.py").write_text(OFFICE_ENTRY)
    if family == "swe_together":
        preserved = source["preserved_source"]
        _write_json(assets / "canonical_goals.json", contract["canonical_goals"])
        (assets / "README.md").write_text(preserved["original_instruction"])
        (assets / "user_simulation_prompt.md").write_text(preserved["original_user_simulation_prompt"])
        reference = preserved.get("reference_patch", "")
        if isinstance(reference, dict):
            reference = reference.get("patch", "")
        (assets / "oracle.patch").write_text(reference)
        original_prompt = root / "multiturn_user_sim_bench/repos/SWE-Together/eval/correctness/prompts/judge_phase2_system.md"
        shutil.copyfile(original_prompt, assets / "judge_phase2_system.md")
    if family == "multi_swe_bench":
        ref = source["preserved_source"]["assets"]["raw_source_record"]
        data = _asset_bytes(ref, asset_resolver, root)
        row = json.loads(data.decode().splitlines()[int(ref["line_number"]) - 1])
        # Never expose the gold implementation to the actor or use it as its patch.
        row.pop("fix_patch", None)
        _write_json(assets / "upstream_record.json", row)
    manifest = [{"path": str(p.relative_to(destination)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted(assets.rglob("*")) if p.is_file()]
    config = {
        "schema_version": "gander-native-evaluation-v1", "benchmark": source["benchmark"],
        "family": family, "mechanism": MECHANISMS[family],
        "evaluation_timing": "after_actor_quiescence_before_container_cleanup",
        "contract": "contract.json", "source": "source.json", "assets": manifest,
        "task_success": ("null; report continuous task_score" if family == "toolsandbox"
                         else "native binary success; null if evaluator execution fails"),
        "score_metric": "toolsandbox_native_similarity" if family == "toolsandbox" else "binary_task_success",
        "native_score_preserved": True, "judge_model": "qwen3.8-max",
        "workspace": source.get("environment", {}).get("manifest", {}).get("workspace"),
        "threshold": None if family == "toolsandbox" else (0.85 if family == "swe_together" else 1.0),
    }
    _write_json(destination / "evaluation.json", config)
    (destination / "run_native.py").write_text(
        '"""Run only while the corresponding task environment still exists."""\n'
        'from gander_benchmark.evaluation.cli import main\n'
        'if __name__ == "__main__": main(default_package_dir=__import__("pathlib").Path(__file__).parent)\n')
    return config


OFFICE_ENTRY = '''import json, sys
from utils import evaluate
cfg = json.load(open(sys.argv[1]))
checks=[]
for item in cfg["evaluation"]:
    fn=getattr(evaluate,item["function"])
    ok=bool(fn(sys.argv[2],item["args"]))
    checks.append({"function":item["function"],"passed":ok})
print("GANDER_NATIVE_JSON="+json.dumps({"passed":all(x["passed"] for x in checks),"checks":checks}))
'''
