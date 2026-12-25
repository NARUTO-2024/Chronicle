# Native acceptance adapters

`compile_evaluation(original_source, sample_dir / "evaluation")` copies the exact
sample acceptance contract and evaluator-only assets. It does not evaluate a
candidate. `evaluate(context)` runs after all actors are quiescent and before the
task container or structured business engine is closed. The caller must keep
these private assets away from both actors during collection.

| Family | Original acceptance preserved |
|---|---|
| tau2-bench | `evaluate_simulation`, original reward basis, real message/tool replay, DB/device state, communicate/action checks and configured NL assertions |
| ToolSandbox | The live scenario evaluator and full execution context: milestone and minefield graphs, state history, guardrails and real tool traces |
| SWE-TaskFlow | SWE-bench Pro V1 test-only preparation, per-task shell runner and parser, all original F2P/P2P cases |
| SWE-bench Lite | Frozen `eval_script`, named upstream repository log parser, original F2P/P2P sets |
| OfficeBench | Original evaluation functions on actual output files, with all sample-specific assertions |
| SWE-Together | Frozen completeness goals and Phase-2 prompt; an agentic judge inspects the live repository and may run the original tests; native success threshold 0.85 |
| Multi-SWE-bench | Original repository `Instance` test runner/parser, baseline results and `Report`; all original P2P/F2P/S2P/N2P groups must remain satisfied |
| SWE-Interact | Final-step handoff verifier, original clean-tree/commit checks and canonical tests/rubrics; native reward retained |

ToolSandbox reports its continuous similarity as `task_score`; `task_success`
is null because no binary completion is asserted. `strict_full_score_success`
is diagnostic only. Other families retain binary task success, including
SWE-Together's original 0.85 threshold. Infrastructure errors have
`status=evaluator_error` and a null score. A valid continuous score and an
evaluator error are distinguished by status and `score_metric`.

The reviewed `acceptance_v1` amendments are explicit, sample-specific files:
`acceptance_revision.json` beside each affected script, registered by digest
inside `evaluation/evaluation.json`. Loading verifies the declaration, sample
identity and exact script hash. Frozen original source, contract and tests stay
unchanged. The runner executes original acceptance first and retains that result.
Amendments never change Checklist or silently fix execution failures.

- Three ToolSandbox contracts correct a reminder timestamp or a negative
  minefield that the script had inverted after supplying the missing location.
  Removing a minefield alone cannot pass: successful real execution and a correct
  public answer are required. The live reminder evaluator changes one target cell
  in a copy of the original evaluator and reruns it against the live context.
- Two tau2 communication checks use the same Qwen3.8 Max judge transport as
  Checklist. Only real public assistant speech is positive evidence. The original
  reward basis, DB/actions and other state checks remain authoritative.
- One tau2 script says at most 2GB; its revised quantity assertion permits a
  positive amount up to 2GB but still requires MMS recovery. Another script still
  says exactly 2GB; its simulator's 1GB deviation is deliberately not accepted.
- Two Office mail tasks use private, executable amended checkers on real source
  emails and decoded PDF/DOCX contents. The dates, complete frozen source inventory
  and permitted output paths are bound in the amendment, not inferred from a score.

`native_score` always retains the original frozen score. `revised_score` and
`task_score` hold any amended score. Full evidence is in `original_native_result`
and the revision details. Consequently, an aggregate containing continuous and
binary results is a mean task score, not a task completion rate.

`context` contains `package_dir`, `run_dir`, and, for code/file environments,
`container_id` and `workspace`. Optional `command_runner(argv, timeout=...)`
allows a remote Docker transport. Structured tasks use a private
`business_rpc(request)`; `structured.py` is copied into that engine and called
on the original live object. A partial final-state JSON is insufficient to
reconstruct a complete ToolSandbox evaluation. The one-time saved-run correction
uses preserved native predecessor scores and a proven single-mutation state/call
projection for the reminder; it is explicitly labelled and is not described as a
full native replay. Location amendments check the recorded real calls, returns
and subsequent public replies. Unaffected native continuous scores are reused.

SWE-Together additionally requires `judge(messages=..., tools=...)`, an
OpenAI-message-shaped model transport. The default benchmark transport selects
Qwen3.8-Max. Native tau2 NL assertions retain their upstream prompt and parser;
`judge_config` carries the same model connection temporarily over the trusted
engine pipe. No credentials are saved in sample packages or evaluator traces.

Operational adaptations are recorded: SWE-Together inspects the completed
live Docker tree instead of launching another hosted sandbox and applying the
candidate patch a second time; its rubric, evidence requirements, original
prompt and scoring remain intact. SWE-bench Lite's named parser functions come
from the frozen upstream parser copy distributed with SWE-Together; exact
source paths and hashes are in `upstream/provenance.json`. No generic parser
fallback is used.

`upstream/multi_swe_bench` is unmodified original source, not a replacement
checker. Its host dependencies are `dataclasses-json` and `unidiff`. Task-side
Office, tau2 and ToolSandbox dependencies belong to their frozen task images.
Missing libraries, unavailable tests, missing state or malformed judge outputs
produce an evaluator error. The supplied offline tests verify compilation,
asset integrity, lifecycle mapping, original parser use and grading contracts;
they do not claim Docker execution or benchmark scores.
