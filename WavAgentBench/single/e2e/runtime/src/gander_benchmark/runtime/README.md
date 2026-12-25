# Runtime integration

`episode.run_sample(sample_dir, run_dir, package_root=..., runtime_config=...)`
is the asynchronous entry point. Run **one sample per Python process**. Each
attempt owns its containers and output directory. An existing nonempty run
directory is rejected; an API error never silently replays a whole episode.
Importing these modules or calling `bootstrap.inspect_runtime()` does not start
Docker, collect trajectories, or invoke Qwen.

## Episode lifecycle

1. Verify the packaged runtime hashes. Relocate source asset paths in a private
   runtime copy, retaining both frozen-source and relocated-source hashes.
2. Recover each exact image by config digest, using an identical local image,
   the original registry reference, or the bundled original OCI cache. A moved
   registry tag is rejected. Keep the source image user, environment, workdir,
   entrypoint, DNS behavior, original sample initialization and source limits.
3. Start the preserved Codex app-server user simulator and selected system.
   Its original scripts, prompts, event triggers, optional-node coverage and
   user-completion policy are unchanged. It sees public frontend dialogue and
   allowed real environment observations, never private backend execution.
4. Stop this episode's model writers, export actual final artifacts, and invoke
   the sample's **native acceptance evaluator while the Docker containers and
   structured business engine still exist**. Tests may inspect or modify the
   completed task state only at this final phase.
5. Close the business engine and delete only this attempt's owned containers.
   Evaluate the marked frontend interaction against that sample's four checklist
   entries using Qwen. Preserve the two scores independently.

One technical fix is explicit: a simulator whose model service has already
failed cannot answer a backend waiting for user input. That attempt emits an
infrastructure error and is cleaned up; it is not left waiting indefinitely.
This introduces no extra successful-episode time limit or maximum wait count.

`hooks.BeforeCleanupEvaluation` records a real verifier result before cleanup.
ToolSandbox uses continuous `task_score`, `task_success=null`, and `status=ok`.
Other families use `task_success=0/1`. Missing dependencies, invalid termination
evidence or evaluator failures produce a null task score plus an error record.
They are never converted to task failure or success. Explicit `acceptance_v1`
amendments are digest-bound to their samples and scripts, preserve the original
native result, and change only declared conflicting conditions or communication
semantics. The separate interaction accuracy remains the mean of the original
four binary checklist entries.

## Replace the evaluated system

Set these references under the runtime config's `plugins` object:

```json
{
  "backend": "my_system:make_backend",
  "harness": "my_system:make_harness",
  "frontend": "my_system:make_frontend"
}
```

Factories use the protocols in `contracts.py`:

| Factory | Arguments | Return value |
| --- | --- | --- |
| Backend | `ComponentContext` | `native`, `name`, async `start()` / `close()` |
| Harness | `ComponentContext`, backend | `native`, factual `tasks(owner_id)` / `runs(owner_id)`, async `close()` |
| Frontend | `FrontendContext` | `owner_id`, `error`, `is_busy`, real `history`, async `start()` / `send_user()` / `close()` |

The frontend obtains its selected harness through `context.harness.native`.
The harness owns the actual tool names, schemas, dispatch and backend adapter.
The frontend must use that system's real schemas. The builtin Qwen frontend
understands Gander; selecting a different harness without its matching frontend
is an explicit configuration error. Backend plugins can be replaced separately
when they implement the provider contract expected by the chosen harness.

`LifecycleGateway` exposes only factual task/run state to the preserved episode
controller. It does not translate calls into Gander tool names and does not
invent execution evidence. Task status uses `running`, `completed`, `partial`,
`failed`, or `cancelled`; arbitrary model-facing schemas remain in `native`.
Lifecycle records are dataclasses, with at least the fields of `TaskView` and
`RunView`. The builtin Gander adapter retains its complete native ledger records.

Custom frontends must call `on_public_reply` only for actual user-visible
messages, with `event_id`, `text`, `timestamp`, `reply_to_turn_id` and
`request_id`. `send_user` returns an acknowledgement with `accepted_at` after
the real recipient accepts the input. They also emit the following trace
events through `context.component.trace` so the benchmark can reconstruct the
actual four communication channels and causal interaction window:

- `trusted_turn_bound`: `turn_id`, `text` at real input acceptance.
- `frontend_request`: `request_id`, `reply_to_turn_id`, actual `messages`,
  `instructions` and `tools` sent to the frontend.
- `public_reply`: the actual public message fields; never log a planned reply
  as delivered.
- `frontend_tool_call`: `request_id`, `call_id`, `trusted_turn_id`, native `name`
  and actual `arguments`. These names are evidence, not scoring criteria.
- `frontend_tool_result`: `request_id`, `call_id`, actual `result`.
- `backend_result` and `frontend_context_received`: a backend event identifier
  links the real backend message to its actual receipt by the frontend. An
  undelivered backend message must not enter frontend history.

For cancellation with a non-Gander harness, emit factual `backend_run_started`
and `backend_run_stopped` events. An interruption receipt binds `task_id`,
`triggering_delivery_id`, and `outcome="interrupted"`. This evidence is kept
separate from original task completion. Missing receipts stay unknown. The
four checklist criteria remain factual descriptions independent of these
logging conventions and independent of model-facing tool names or arguments.

## Resources and credentials

`runtime_resources.json` maps packaged vendor code, exact image identities,
Codex 0.163.0, the original Office app descriptions and private helper artifacts.
The helpers add harness-specific files without changing the task environment's
PATH, HOME, installed packages, network or source user. Registry-backed images
may be pulled from their original addresses. Locally constructed service images
require their supplied frozen OCI cache; a local tag is not assumed to exist in
a public registry.

Supply `QWEN_API_KEY` for the reference system and judge. The optional
`GANDER_CODEX_BINARY` override must still match the frozen binary SHA256.
Credentials are read in memory and are excluded from sample packages, native
evaluation contexts written to disk, and model trace payloads.

## Principal outputs

- `attempt/summary.json`: collection status, native task verdict and checklist result.
- `attempt/evaluation/task_result.json`: evaluator status, binary success or labelled continuous task score, and any explicit amendment evidence.
- `attempt/native_evaluation/`: actual verifier logs and evidence.
- `attempt/evaluation/interaction_window.json`: marked node's real input history
  and causally bound frontend outputs, excluding future user turns.
- `attempt/evaluation/checklist_result.json`: four binary decisions and accuracy.
- Original private/public traces, simulator decisions, environment receipts,
  final artifacts and cleanup receipts remain available under the attempt.




| --- | --- | --- |









```bash
python -B scripts/report_interaction_experience.py \
  --run-dir paper-benchamark/<new-e2e-run> \
  --output paper-benchamark/<new-e2e-run>/interaction_experience_report.json
```


The unit tests in `tests/test_runtime*.py` exercise ordering, immutable image
identity, future-context exclusion and plugin contracts without a model call or
a container launch. A live run requires a Docker host with enough storage,
network access to any registry-backed source images and the configured model
service.
