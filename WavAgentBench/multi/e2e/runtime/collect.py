"""One real Qwen-user → Qwen-frontend → native Gander/Qwen-backend episode."""
import argparse
import asyncio
import copy
import dataclasses
import json
from pathlib import Path
import time
import traceback
import uuid
from common import ROOT, VENDOR, Trace, append, bootstrap, read, save, sha
from coverage import Coverage
from events import drive


async def run(row, directory, frontend_config=None, turn_scoring=None, *, teacher=True, collect_only=False):
    bootstrap()
    from environment import Docker, TauBusiness, prepare, snapshot, cleanup
    from transport import FrontendTransport, install_backend_fallback
    from simulator import Simulator, SimulatorFailure
    from gander_benchmark.runtime.technical_retry import TechnicalRetryExhausted, backend_failure_reason
    from gander_benchmark.runtime.components import CodexBackend, GanderHarness
    from gander_benchmark.runtime.contracts import ComponentContext
    from gander_snapshot.backend_adapter import load_api_kwargs
    from snapshot_runtime.qwen_frontend import QwenFrontend
    from gander_benchmark.runtime import literal_notes
    from gander_snapshot.permission_adapter import render_backend_permission

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'private_trace').mkdir()
    (directory / 'frozen').mkdir()
    sample = Path(row['directory'])
    if sha(sample / 'collection_script.json') != row['script_sha256']:
        raise ValueError('Collection script changed after plan creation')
    script, original = read(sample / 'collection_script.json'), read(sample / 'original_task.json')
    from gander_chitchat import attach
    script = attach(script, 'training' if row.get('dataset_role') == 'training' else 'benchmark_multi',
                    row['sample_id'], package_root=ROOT)
    persona = read(sample / 'persona.json') if (sample / 'persona.json').exists() else original.get('user_scenario', {}).get('persona')
    coverage = Coverage(script)
    save(directory / 'frozen/row.json', row)
    save(directory / 'frozen/script.json', script)
    save(directory / 'frozen/native_acceptance.json', read(sample / 'native_acceptance.json'))
    save(directory / 'frozen/code_sha256.json', {str(p.relative_to(ROOT)): sha(p)
         for p in [*ROOT.glob('*.py'), *(ROOT / 'prompts').glob('*.md')]})
    trace, public, wake = Trace(directory), [], asyncio.Event()
    env = business = backend = harness = frontend = simulator = transport = None
    started = time.time()
    status, error, reason = 'initializing', None, None
    live = (frontend_config or {}).get('model') == 'gpt-live-1'
    actors_started = False
    scored = set()
    turn_scores = None
    if turn_scoring is None:
        turn_scoring = bool(frontend_config) and row.get('dataset_role') != 'training'
    if frontend_config:
        save(directory / 'frozen/frontend_config.json', frontend_config)

    def update(phase):
        save(directory / 'status.json', {'sample_id': row['sample_id'], 'phase': phase,
             'updated_at': time.time(), 'coverage': coverage.report(), 'public_messages': len(public)})

    async def published(event):
        message = {'id': event['event_id'], 'role': 'assistant', 'text': event['text'],
                   'timestamp': event['timestamp'], 'reply_to_turn_id': event.get('reply_to_turn_id')}
        public.append(message)
        append(directory / 'public_dialogue.jsonl', message)
        if business:
            await asyncio.to_thread(business.rpc, {'op': 'public', 'role': 'assistant', 'text': message['text']})
        wake.set()

    async def assess_new_replies():
        if collect_only:
            return
        for index, message in enumerate(list(public)):
            if message['role'] == 'assistant' and message['id'] not in scored:
                await simulator.score(message, copy.deepcopy(public[:index + 1]))
                scored.add(message['id'])

    async def deliver(node, text, attachments):
        turn = 'turn-' + uuid.uuid4().hex
        boundary = {'turn_id': turn, 'node_id': node['id'] if node else None,
                    'user_text': text, 'literal_attachments': attachments,
                    'environment': env['source_image_id'], 'status': 'pending'}
        # Persist identity BEFORE any environment/input side effect. An uncertain
        # send is never regenerated; the native frontend deduplicates this ID.
        save(directory / 'input_boundaries' / (turn + '.json'), boundary)
        deliveries[turn] = boundary
        receipt = await frontend.send_user(text, turn_id=turn, environment_ref=env['workspace'])
        await accept_delivery(turn, receipt)

    async def accept_delivery(turn, receipt):
        boundary = deliveries[turn]
        if boundary['status'] == 'accepted':
            return
        node_id = boundary['node_id']
        coverage.commit(node_id, turn, receipt)
        if node_id in coverage.nodes:
            simulator.delivered_rules[node_id] = coverage.nodes[node_id]['generation_rule']
        boundary.update(status='accepted', receipt=receipt)
        save(directory / 'input_boundaries' / (turn + '.json'), boundary)
        message = {'id': turn, 'role': 'user', 'text': boundary['user_text'], 'timestamp': receipt['accepted_at'],
                   'node_id': node_id, 'support_response': node_id is None,
                   'speech_kind': 'chitchat' if node_id in coverage.chitchat else 'ordinary'}
        public.append(message)
        append(directory / 'public_dialogue.jsonl', message)
        if live:
            trace('user_delivery', actor='user', delivery_id=turn, text=message['text'],
                  speech_kind=message['speech_kind'], accepted_at=receipt['accepted_at'])
        if business:
            await asyncio.to_thread(business.rpc, {'op': 'public', 'role': 'user', 'text': message['text']})
        save(directory / 'coverage.json', coverage.report())

    deliveries = {}

    async def before_user_delivery(event):
        # Use the original frontend's actual queue-consumption hook, not enqueue
        # time, to freeze history and expose notes for this specific input.
        turn = event['turn_id']
        boundary = deliveries[turn]
        fresh = [r for r in boundary['literal_attachments'] if r['path'] not in notes.published]
        if fresh:
            receipt = await asyncio.to_thread(literal_notes.publish_exact_notes, env, fresh)
            for record in receipt['records']:
                notes.published[record['path']] = {'sha256': record['sha256'], 'delivery_id': turn}
            save(directory / 'literal_notes' / (turn + '.json'), receipt)
            if live:
                save(directory / 'literal_notes/published.json', notes.published)
        boundary.update(frontend_history_before=copy.deepcopy(frontend.history),
                        public_history=copy.deepcopy(public), status='at_input_boundary')
        save(directory / 'input_boundaries' / (turn + '.json'), boundary)

    async def watchdog():
        while True:
            await asyncio.sleep(5)
            if backend_failure_reason(backend):
                raise TechnicalRetryExhausted('backend')
            if trace.progress.expired():
                raise TimeoutError('No actual dialogue/backend progress for 600 seconds')

    try:
        update('preparing_environment')
        env = await asyncio.to_thread(prepare, row, directory)
        notes = literal_notes.LiteralNotes(env)
        literal_notes.install_backend_reader({str(directory.resolve()): notes})
        if not live:
            install_backend_fallback()
        if env['environment_kind'] == 'tau3_native':
            business = await asyncio.to_thread(TauBusiness, env, trace)
        elif env['environment_kind'] == 'training_structured':
            from training_runtime import TrainingBusiness
            business = await asyncio.to_thread(TrainingBusiness, env, trace)
        permission = render_backend_permission(None, directory / 'frozen/backend_permission.md')
        instructions = (business.instructions if business else '') + '\n' + permission
        context = ComponentContext(env, trace, Docker(directory), business, load_api_kwargs(), instructions)
        if live:
            from live_components import build
            prompt = ''
            backend, harness, frontend = build(context, frontend_config, published, before_user_delivery)
        elif (frontend_config or {}).get('mode') == 'gpt_live_1_audio':
            import sys as _sys
            from types import SimpleNamespace as _NS
            _pilot_dir = '.'
            if _pilot_dir not in _sys.path:
                _sys.path.insert(0, _pilot_dir)
            import live_api_e2e_frontends as _glf
            backend = CodexBackend(context)
            audit = backend.relay._audit
            def relay_audit(event, **fields):
                audit(event, **fields)
                key = ('backend', fields.get('request_id'))
                if event == 'request_body':
                    trace.progress.begin(key)
                elif event == 'request_end':
                    trace.progress.end(key)
            backend.relay._audit = relay_audit
            harness = _glf.GptLive1Harness(context, backend)
            _opts = {
                'tts_endpoint': frontend_config['tts_endpoint'],
                'asr_endpoints': frontend_config['asr_endpoints'],
                'live_api_key_file': frontend_config['live_api_key_file'],
                'model_name': frontend_config.get('model_name', 'gpt-live-1'),
                'backend_name': backend.name,
            }
            _comp_ctx = _NS(environment=env, trace=trace, options=_opts)
            _fctx = _NS(
                component=_comp_ctx,
                harness=harness,
                owner_id='multi-gptlive-' + uuid.uuid4().hex,
                episode_id=env['episode_id'],
                on_public_reply=published,
                goal_version=lambda _: 'g0',
            )
            frontend = _glf.GptLive1AudioFrontend(_fctx)
            frontend.before_user_delivery = before_user_delivery
            prompt = _glf.GPT_LIVE_INSTRUCTIONS
        elif (frontend_config or {}).get('mode') == 'pure_backbrain':
            import sys as _sys
            _pb_dir = '.'
            if _pb_dir not in _sys.path:
                _sys.path.insert(0, _pb_dir)
            import pure_backbrain_actor as _pba
            _pba.NOTE_MANAGERS[str(directory.resolve())] = notes
            backend = _pba.Actor(context)
            harness = _pba.Lifecycle(context, backend)
            frontend = _pba.View(backend, 'multi-' + uuid.uuid4().hex, published, before_user_delivery)
            prompt = _pba.PURE_BACKBRAIN_UPPERBOUND_SYS
        elif (frontend_config or {}).get('mode') == 'text_http':
            import sys as _sys
            from types import SimpleNamespace as _NS
            for _d in (
                '.',
                '.',
            ):
                if _d not in _sys.path:
                    _sys.path.insert(0, _d)
            import stage4_e2e_frontend_text as _ft
            from snapshot_runtime import qwen_frontend as _native_qf
            backend = CodexBackend(context)
            audit = backend.relay._audit
            def relay_audit(event, **fields):
                audit(event, **fields)
                key = ('backend', fields.get('request_id'))
                if event == 'request_body':
                    trace.progress.begin(key)
                elif event == 'request_end':
                    trace.progress.end(key)
            backend.relay._audit = relay_audit
            harness = GanderHarness(context, backend)
            _opts = {
                'thinker_endpoint': frontend_config['thinker_endpoint'],
                'harness': frontend_config.get('harness', 'gander_rl_unified'),
                'model_name': frontend_config.get('model_name', 'DeepSeek-V4.1-Flash-1017'),
                'backend_name': backend.name,
            }
            _comp_ctx = _NS(environment=env, trace=trace, options=_opts)
            _fctx = _NS(
                component=_comp_ctx,
                harness=harness,
                owner_id='multi-' + uuid.uuid4().hex,
                episode_id=env['episode_id'],
                on_public_reply=published,
                goal_version=lambda _: 'g0',
            )
            _tclient = _ft.TurnTextFrontendClient(_fctx)
            _hp = _ft.HarnessProfile.load(_opts['harness'])
            class _MultiTurnTextFrontend(_native_qf.QwenFrontend):
                async def close(self):
                    await super().close()
                    await self.client.close()
            frontend = _MultiTurnTextFrontend(
                harness.native,
                _fctx.owner_id,
                env['episode_id'],
                on_public_reply=published,
                trace=trace,
                client=_tclient,
                provider_name=backend.name,
                goal_version=lambda _: 'g0',
                system_prompt=_hp.combined_base_prompt,
                max_output_tokens=2048,
                before_user_delivery=before_user_delivery,
            )
            prompt = _hp.combined_base_prompt
        else:
            backend = CodexBackend(context)
            # Retain reference relay audit and account for its bounded inference time.
            audit = backend.relay._audit
            def relay_audit(event, **fields):
                audit(event, **fields)
                key = ('backend', fields.get('request_id'))
                if event == 'request_body':
                    trace.progress.begin(key)
                elif event == 'request_end':
                    trace.progress.end(key)
            backend.relay._audit = relay_audit
            harness = GanderHarness(context, backend)
            prompt = (VENDOR / 'prompts/e2e_v6/frontend_system.md').read_text()
            frontend_class = QwenFrontend
            if frontend_config:
                from gander_inference import Client, frontend_type
                from snapshot_runtime import qwen_frontend as native
                transport = Client(directory, trace, frontend_config, env['episode_id'])
                frontend_class = frontend_type(native)
                if frontend_config.get('system_prompt'):
                    prompt = frontend_config['system_prompt']
            else:
                transport = FrontendTransport(directory, trace)
            if teacher and row.get('dataset_role') == 'training' and frontend_config is None:
                from gander_chitchat import TEACHER_HINT
                prompt += '\n' + TEACHER_HINT
            frontend = frontend_class(harness.native, 'multi-' + uuid.uuid4().hex, env['episode_id'],
                on_public_reply=published, trace=trace, client=transport, provider_name=backend.name,
                goal_version=lambda _: 'g0', system_prompt=prompt, max_output_tokens=4096,
                before_user_delivery=before_user_delivery)
        (directory / 'frozen/frontend_system.md').write_text(prompt)
        simulator = Simulator(directory, script, original, persona, notes, business)
        simulator.include_delivery_receipts = collect_only
        simulator.window_collection_target = row.get('window_collection_target') if collect_only else None
        await backend.start()
        await frontend.start()
        actors_started = True
        trace.progress.mark()
        update('collecting')
        dialog = asyncio.create_task(drive(frontend=frontend, harness=harness, simulator=simulator,
            coverage=coverage, public=public, wake=wake, assess=assess_new_replies,
            deliver=deliver, trace=trace, update=update,
            pending_deliveries=lambda: any(b['status'] != 'accepted' for b in deliveries.values())))
        guard = asyncio.create_task(watchdog())
        done, _ = await asyncio.wait([dialog, guard], return_when=asyncio.FIRST_COMPLETED)
        try:
            if guard in done:
                guard.result()
            reason = dialog.result()
            status = 'record_complete' if coverage.report()['satisfied'] else 'coverage_incomplete'
        finally:
            for task in (dialog, guard):
                if not task.done():
                    task.cancel()
            await asyncio.gather(dialog, guard, return_exceptions=True)
    except Exception as exc:
        # send_user may raise before drive observes frontend.error. Preserve
        # the client's exhausted-TTS marker on this synchronous exit as well.
        live_transport_error = live and (not actors_started or getattr(getattr(frontend, 'session', None), 'error', None))
        status = 'technical_failed' if isinstance(exc, (TimeoutError, TechnicalRetryExhausted,
                  SimulatorFailure)) or frontend is None or getattr(transport, 'exhausted', False) or live_transport_error else 'collection_failed'
        error = {'type': type(exc).__name__, 'message': str(exc)}
        (directory / 'error.log').write_text(traceback.format_exc())
    finally:
        update('finalizing')
        save(directory / 'collection_termination.json', {'status': status, 'reason': reason, 'error': error,
             'native_reason': 'user_stop' if status in {'record_complete', 'coverage_incomplete'} else
                              'timeout' if error and error['type'] == 'TimeoutError' else 'infrastructure_error'})
        if harness and frontend:
            save(directory / 'final_task_state.json', [dataclasses.asdict(t) if dataclasses.is_dataclass(t)
                 else vars(t) for t in harness.tasks(frontend.owner_id)])
        quiescent = True
        # The reference close wrapper shields and drains accepted native USER
        # actions. Never snapshot or grade while any actor may still mutate.
        _seen_comp = set()
        for component in (simulator.user_actions if simulator else None, frontend, harness, backend, transport):
            if component and id(component) not in _seen_comp:
                _seen_comp.add(id(component))
                try:
                    await asyncio.wait_for(component.close(), timeout=180)
                except Exception as exc:
                    quiescent = False
                    append(directory / 'finalization_errors.jsonl', {'component': type(component).__name__, 'error': str(exc)})
        if simulator:
            try:
                # If cancellation raced the accepted future, recover the actual
                # native receipt; do not send again or invent a successful input.
                for row_trace in trace.rows:
                    turn = row_trace.get('turn_id')
                    if row_trace['event'] == 'trusted_turn_bound' and turn in deliveries:
                        await accept_delivery(turn, {k: row_trace[k] for k in
                            ('turn_id', 'receipt_key', 'accepted_at', 'context_revision')})
                await assess_new_replies()
                await simulator.close()
            except Exception as exc:
                append(directory / 'finalization_errors.jsonl', {'component': 'Simulator', 'error': str(exc)})
        if frontend:
            save(directory / 'frontend_history.json', frontend.history)
        # Keep native environment evaluation independent from coverage and user belief.
        if env and quiescent:
            try:
                await asyncio.to_thread(snapshot, env, business)
                if collect_only:
                    verdict = {'status': 'not_requested', 'reason': 'trajectory_collection_only'}
                else:
                    from evaluate import evaluate
                    verdict = await asyncio.to_thread(evaluate, row, env, business)
                save(directory / 'native_evaluation.json', verdict)
            except Exception as exc:
                save(directory / 'native_evaluation.json', {'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)})
            if turn_scoring and public:
                try:
                    from turn_scoring import score
                    update('scoring_turns')
                    turn_scores = await score(directory, persona)
                except Exception as exc:
                    turn_scores = {'status': 'error', 'error_type': type(exc).__name__, 'error': str(exc)}
                    save(directory / 'turn_evaluation/error.json', turn_scores)
            if business:
                try:
                    await asyncio.to_thread(business.close)
                except Exception as exc:
                    append(directory / 'finalization_errors.jsonl', {'component': 'business', 'error': str(exc)})
            try:
                await asyncio.to_thread(cleanup, env)
            except Exception as exc:
                save(directory / 'cleanup.json', {'status': 'error', 'error': str(exc)})
        elif env:
            status = 'technical_failed'
            reason = 'unsafe_to_evaluate_actors_not_quiescent'
            save(directory / 'native_evaluation.json', {'status': 'error', 'error': 'unsafe_to_evaluate_actors_not_quiescent'})
            save(directory / 'cleanup.json', {'status': 'retained_actors_not_quiescent'})
            save(directory / 'collection_termination.json', {'status': status, 'reason': reason,
                 'error': error, 'native_reason': 'infrastructure_error'})
        result = {'sample_id': row['sample_id'], 'split': row['split'], 'domain': row['domain'],
                  'status': status, 'termination_reason': reason, 'error': error,
                  'coverage': coverage.report(), 'started_at': started, 'finished_at': time.time(),
                  'interaction_experience': simulator.experience_summary() if simulator and not collect_only else None,
                  'turn_evaluation': turn_scores,
                  'native_evaluation': read(directory / 'native_evaluation.json') if (directory / 'native_evaluation.json').exists() else None}
        save(directory / 'summary.json', result)
        update(status)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sample', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=ROOT / 'manifest.json')
    p.add_argument('--frontend-config', type=Path)
    p.add_argument('--score-turns', action='store_true', help='Also score every actual frontend input for Qwen collection')
    args = p.parse_args()
    row = next(r for r in read(args.manifest)['records'] if r['sample_id'] == args.sample)
    result = asyncio.run(run(row, args.output, read(args.frontend_config) if args.frontend_config else None,
                            True if args.score_turns else None))
    print(json.dumps({k: result[k] for k in ('sample_id', 'status', 'coverage')}, ensure_ascii=False))
