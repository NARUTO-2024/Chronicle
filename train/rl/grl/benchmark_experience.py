"""The benchmark's online, same-simulator-thread interaction experience.

The two collection snapshots predate this benchmark feature.  We load the
benchmark's pure contracts and its exact assessment methods, without importing
its competing ``gander_e2e`` package over the running collection snapshot.
No offline judge, model call, Docker or accelerator is created on import.

Benchmark scores remain integers 0..2.  Only the RL reward interface maps the
benchmark mean to ``e = overall_mean / 2``; this mapping is not a benchmark rule.
"""
from __future__ import annotations

import ast
import asyncio
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

from .runtime import atomic, digest, fingerprint

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / 'benchmark/CVPR-2027/CVPR-becnhmark'
ADAPTER_VERSION = 'grl-benchmark-experience-online-v1'


def _root(value=None):
    path = Path(value or DEFAULT_ROOT).resolve()
    if path.name == 'src':
        path = path.parent
    if not (path / 'vendor/gander_e2e/gander_e2e/interaction_experience.py').is_file():
        raise ValueError('Benchmark interaction-experience source is unavailable: ' + str(path))
    return path


def _definition(path, name, owner=None):
    """Extract an unchanged, named official definition with original line IDs."""
    body = ast.parse(Path(path).read_text()).body
    if owner:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == owner)
    return copy.deepcopy(next(n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name))


def _compile(path, name, namespace, owner=None):
    node = _definition(path, name, owner)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_contract(benchmark_root=None):
    root = _root(benchmark_root)
    source = root / 'vendor/gander_e2e/gander_e2e/interaction_experience.py'
    spec = importlib.util.spec_from_file_location('_grl_benchmark_experience_' + digest(source), source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def provenance(benchmark_root=None):
    root = _root(benchmark_root)
    vendor = root / 'vendor/gander_e2e'
    contract = load_contract(root)
    paths = [vendor / 'gander_e2e/interaction_experience.py', vendor / 'gander_e2e/runtime.py',
             vendor / 'gander_snapshot/service_turn.py']
    return {'adapter_version': ADAPTER_VERSION, 'version': contract.VERSION,
            'benchmark_root': str(root), 'scale': [0, 2], 'same_simulator_thread': True,
            'trigger': 'each_delivered_frontend_public_reply_before_decide_and_close',
            'prompt_sha256': {name: digest(vendor / 'prompts/e2e_v6' / name) for name in contract.PROMPT_NAMES},
            'source_sha256': {str(p.relative_to(root)): digest(p) for p in paths},
            'rl_mapping': {'formula': 'e = overall_mean / 2', 'input_scale': [0, 2], 'output_scale': [0, 1]}}


def install_transport_phases(service_module, benchmark_root=None):
    """Reuse official transport, after verifying that only its phase gate differs.

    The native-user-tool gate still permits actions only during DECIDE.  The
    original transport globals/session/locks are retained, so CLASSIFY and
    SCORE cannot create a parallel thread or bypass pending-turn recovery.
    """
    root = _root(benchmark_root)
    path = root / 'vendor/gander_e2e/gander_snapshot/service_turn.py'
    cls = service_module.ServiceTurnClient
    if getattr(cls, '_grl_experience_phase_extension', None):
        _require(cls._grl_experience_phase_extension == digest(path), 'Benchmark transport source changed')
        return
    original = _definition(service_module.__file__, 'turn', 'ServiceTurnClient')
    official = _definition(path, 'turn', 'ServiceTurnClient')
    normalized = copy.deepcopy(original)
    gate = normalized.body[0]
    _require(isinstance(gate, ast.If) and isinstance(gate.test, ast.Compare)
             and isinstance(gate.test.left, ast.Name) and gate.test.left.id == 'phase'
             and isinstance(gate.test.comparators[0], ast.Set), 'Unexpected collector transport phase gate')
    names = {item.value for item in gate.test.comparators[0].elts}
    _require(names in ({'DECIDE', 'GENERATE'}, {'DECIDE', 'GENERATE', 'CLASSIFY', 'SCORE'}),
             'Unexpected collector transport phases')
    gate.test.comparators[0] = copy.deepcopy(official.body[0].test.comparators[0])
    _require(ast.dump(normalized, include_attributes=False) == ast.dump(official, include_attributes=False),
             'Collector transport has substantive differences; exact benchmark reuse needs review')
    namespace = dict(vars(service_module))
    cls.turn = _compile(path, 'turn', namespace, 'ServiceTurnClient')
    cls._grl_experience_phase_extension = digest(path)


class _State:
    def __init__(self, owner):
        self.owner = owner
        self.single = isinstance(owner.state, dict)
        self.data = owner.state if self.single else owner.state.data
        self.directory = Path(owner.directory).parent
        self.script = owner.script if self.single else owner.state.script

    def save(self):
        return self.owner._save() if self.single else self.owner.state.save()

    def exclude_api_time(self, elapsed):
        if not self.single:
            return self.owner.state.exclude_api_time(elapsed)
        # Single v4 has no query/cancellation timers. Preserve an audit of the
        # added read-only calls without manufacturing a new timer policy.
        self.data['interaction_experience_api_seconds'] = self.data.get('interaction_experience_api_seconds', 0.0) + elapsed
        self.save()


class OnlineExperience:
    """Adapter exposing the benchmark simulator contract to either collector."""
    def __init__(self, owner, runtime, benchmark_root=None):
        self.owner, self.runtime = owner, runtime
        self.benchmark_root = _root(benchmark_root)
        self.state = _State(owner)
        self.directory = Path(owner.directory)
        self.prompt_root = self.benchmark_root / 'vendor/gander_e2e/prompts/e2e_v6'
        self.metadata = provenance(self.benchmark_root)
        pinned = getattr(runtime, '_grl_benchmark_experience', None)
        if pinned is not None:
            _require(self.metadata == pinned, 'Benchmark experience source changed after runtime installation')
        self.prompt_policy = {'phase_prompt_sha256': self.metadata['prompt_sha256']}
        self.turn_lock = getattr(owner, 'turn_lock', asyncio.Lock())
        self.experience_lock = asyncio.Lock()
        self.close_lock = asyncio.Lock()
        self.max_attempts = owner.max_attempts
        self._experience_service_closed = False
        self._experience_transport_error = None
        source = self.benchmark_root / 'vendor/gander_e2e/gander_e2e/runtime.py'
        # These are exact official methods, not copies of category heuristics,
        # score scales, parsing or failure handling maintained in the RL code.
        namespace = {'asyncio': asyncio, 'copy': copy, 'json': json, 'Path': Path,
                     're': re, 'time': time, 'require': _require, 'atomic_json': atomic,
                     'sha256': digest, 'object_hash': fingerprint,
                     'experience': load_contract(self.benchmark_root),
                     'common_transient_error': runtime.common_transient_error,
                     'SimulatorRetryExhausted': runtime.SimulatorRetryExhausted,
                     'ServiceTransportError': runtime.ServiceTransportError}
        _compile(source, 'parse_semantic_object', namespace)
        # Only semantic=True is used here; DECIDE/GENERATE remain the original
        # host protocol and pass through the same service session.
        for name in ('turn', '_save_experience', 'score_pending_public_replies'):
            method = _compile(source, name, namespace, 'E2ESimulator')
            setattr(self, name, method.__get__(self, type(self)))
        atomic(self.state.directory / 'interaction_experience/provenance.json', self.metadata)

    @property
    def service(self):
        return self.owner.client if self.state.single else self.owner.service

    def _record_retry(self, phase, ident, attempt, error):
        method = self.owner._retry_log if self.state.single else self.owner._record_retry
        return method(phase, ident, attempt, error)

    def _experience_view(self):
        path = self.state.directory / 'public_dialogue.jsonl'
        # The delivery log is written immediately, before queued event ingest.
        # Reading it here matches the benchmark's live adapter.public frontier.
        if path.is_file():
            history = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            history = self.state.data.get('public_history', [])
        observations = copy.deepcopy(self.state.data.get('observations', {}))
        if self.state.single:
            # HostProtocol admits only receipt-backed user observations. Keep
            # all original fields and explicitly map its equivalent schema;
            # never infer an observation from backend state or public claims.
            observations = {ident: {**row, 'actor': 'simulator_observer',
                'path_or_resource': row.get('resource'), 'claim': row.get('content'),
                'rl_schema_adapter': 'single_HostProtocol_accepted_user_observation'}
                for ident, row in observations.items()}
        return {'script': {'persona': copy.deepcopy(self.state.script.get('persona', {}))},
                'data': {'public_history': copy.deepcopy(history), 'observations': observations}}

    async def settle_before_host_turn(self):
        """A failed assessment must not leave a physical turn ahead of DECIDE."""
        error = self._experience_transport_error
        if error is None:
            return
        _require(hasattr(self.service, 'prepare_retry'), 'Pending simulator assessment cannot be recovered')
        for attempt in range(1, self.max_attempts + 1):
            try:
                await self.service.prepare_retry(error)
                self._experience_transport_error = None
                return
            except asyncio.CancelledError:
                raise
            except Exception as recovery:
                self._record_retry('EXPERIENCE_RECOVERY', 'experience-recovery', attempt, recovery)
                if attempt == self.max_attempts:
                    raise
                await asyncio.sleep(attempt)


def _session(owner, runtime, root):
    if not hasattr(owner, '_grl_experience'):
        owner._grl_experience = OnlineExperience(owner, runtime, root)
    return owner._grl_experience


def simulator_type(base, runtime, benchmark_root=None, *, single):
    """Use the existing simulator object/client; never create another session."""
    root = _root(benchmark_root)
    class WithBenchmarkExperience(base):
        async def decide(self, *args, **kwargs):
            if single:
                # Single's original decide synchronizes at its entry. Do the
                # same before assessment, including fresh trusted observations.
                public = args[0] if args else kwargs['public_history']
                observations = args[1] if len(args) > 1 else kwargs.get('observations')
                self.sync(public, observations=observations)
            session = _session(self, runtime, root)
            await session.score_pending_public_replies()
            await session.settle_before_host_turn()
            return await super().decide(*args, **kwargs)

        async def close(self):
            session = _session(self, runtime, root)
            async with session.close_lock:
                publisher_error = None
                # The benchmark closes frontend publishers first: close() may
                # deliver a final real reply. Keep this same simulator thread
                # alive until that delivery has been classified and scored.
                provider = getattr(runtime, '_grl_experience_frontends', None)
                for frontend in provider() if callable(provider) else ():
                    try:
                        await frontend.close()
                    except Exception as error:
                        publisher_error = error
                        session.state.data.setdefault('interaction_experience_publisher_close_errors', []).append(
                            {'error_type': type(error).__name__, 'at': time.time()})
                        session.state.save()
                try:
                    await session.score_pending_public_replies()
                finally:
                    try:
                        await super().close()
                    finally:
                        session._experience_service_closed = True
                if publisher_error is not None:
                    raise publisher_error
    WithBenchmarkExperience.__name__ = 'BenchmarkExperience' + base.__name__
    return WithBenchmarkExperience


def install_online_experience(runtime, *, pipeline, benchmark_root=None, expected_provenance=None):
    root = _root(benchmark_root)
    metadata = provenance(root)
    if expected_provenance is not None:
        _require(expected_provenance == metadata, 'Pinned benchmark experience source/prompt contract changed')
    if getattr(runtime, '_grl_benchmark_experience', None):
        _require(runtime._grl_benchmark_experience == metadata, 'Experience runtime policy changed')
        return metadata
    service_module = importlib.import_module('gander_snapshot.service_turn')
    install_transport_phases(service_module, root)
    if pipeline == 'single':
        module = importlib.import_module('train_collect.framework_single_simulator.simulator')
        cls = simulator_type(module.HostSimulator, runtime, root, single=True)
        module.HostSimulator = runtime.SingleSimulator = cls
        if 'train_collect.single_framework_v4' in sys.modules:
            sys.modules['train_collect.single_framework_v4'].HostSimulator = cls
    elif pipeline == 'e2e':
        runtime.E2ESimulator = simulator_type(runtime.E2ESimulator, runtime, root, single=False)
    else:
        raise ValueError('Unknown collection pipeline: ' + str(pipeline))
    original_manifest = runtime.runtime_manifest
    runtime.runtime_manifest = lambda: {**original_manifest(), 'rl_interaction_experience': metadata}
    runtime._grl_benchmark_experience = metadata
    return metadata


def experience_from_ledger(branch, *, persona=None, judge=None, directory=None, benchmark_root=None):
    """Validate recorded live judgments; never rejudge missing evidence offline."""
    root = _root(benchmark_root or getattr(judge, '_grl_benchmark_source', None))
    contract = load_contract(root)
    public_path = Path(branch['public_dialogue'])
    attempt = Path(branch.get('attempt_dir') or public_path.parent)
    folder = attempt / 'interaction_experience'
    required = [folder / name for name in ('records.json', 'summary.json')]
    if not all(path.is_file() for path in required):
        raise ValueError('Online same-simulator-thread experience ledger missing; offline replacement forbidden')
    records, recorded = [json.loads(path.read_text()) for path in required]
    expected = provenance(root)
    if (folder / 'provenance.json').is_file():
        source = json.loads((folder / 'provenance.json').read_text())
        _require(source == expected, 'Experience benchmark source/prompt provenance mismatch')
    else:
        # The direct benchmark stores the same original ledger/request evidence
        # without the old RL adapter's extra provenance file.
        from .benchmark_bridge import provenance as direct_provenance
        manifest = json.loads((attempt.parent / 'runtime_manifest.json').read_text())
        source = manifest['collector_manifest'].get('grl_benchmark_contract')
        _require(source == direct_provenance(root), 'Direct benchmark experience source/prompt provenance mismatch')
    _require(recorded.get('same_simulator_thread') is True, 'Experience is not from the live simulator thread')
    _require(recorded.get('prompt_sha256') == expected['prompt_sha256'], 'Experience prompt hashes differ')
    public = [json.loads(line) for line in public_path.read_text().splitlines() if line.strip()]
    replies = {row['id']: row for row in public if row.get('role') == 'assistant'}
    _require(len(replies) == sum(row.get('role') == 'assistant' for row in public), 'Duplicate actual public reply IDs')
    _require({row.get('message_id') for row in records} == set(replies), 'Experience ledger does not cover actual public replies')
    thread_ids = {row.get('thread_id') for row in records}
    _require(len(thread_ids) == 1 and None not in thread_ids and '' not in thread_ids,
             'Experience records must bind one live simulator thread')
    for row in records:
        target = replies[row['message_id']]
        _require(row.get('version') == contract.VERSION, 'Experience record version mismatch')
        _require(row.get('target_reply_sha256') == fingerprint({'id': target['id'], 'text': target['text']}),
                 'Experience target differs from the delivered reply')
        if row.get('status') == 'scored':
            # Retain the recorded per-reply request/response evidence instead
            # of trusting a summary scalar from a previous generic judge.
            for phase, field in (('CLASSIFY', 'classification_request'), ('SCORE', 'scoring_request')):
                relative = Path(row[field])
                _require(not relative.is_absolute() and '..' not in relative.parts,
                         'Experience request path escapes this attempt')
                request_path = attempt / relative
                request = json.loads(request_path.read_text())
                _require(request.get('thread_id') == row['thread_id'] and request.get('phase') == phase,
                         'Experience request does not bind its live simulator thread and phase')
                expected_prompt = contract.CLASSIFY_PROMPT if phase == 'CLASSIFY' else contract.SCORE_PROMPTS[row['category']]
                _require(request.get('prompt') == expected_prompt, 'Experience request uses the wrong category prompt')
                _require(request.get('prompt_text') == (root / 'vendor/gander_e2e/prompts/e2e_v6' / expected_prompt).read_text(),
                         'Experience request prompt bytes differ from benchmark')
                packet = request.get('input', {})
                unclassified_packet = {key: value for key, value in packet.items() if key != 'category'}
                _require(fingerprint(unclassified_packet) == row.get('input_sha256'), 'Experience request evidence changed')
                reply_path = request_path.with_name(request_path.name.replace('.request.json', '.response.json'))
                reply = json.loads(reply_path.read_text())
                if phase == 'CLASSIFY':
                    _require(contract.validate_classification(reply) == row.get('classification'), 'Classification ledger differs from response')
                else:
                    _require(contract.validate_score(reply) == {key: row[key] for key in ('score', 'reason', 'evidence', 'limitations')},
                             'Score ledger differs from response')
    aggregate = contract.aggregate(records)
    _require(all(recorded.get(key) == value for key, value in aggregate.items()), 'Experience summary differs from official aggregation')
    if aggregate['overall_mean'] is None:
        raise ValueError('No successfully scored actual public replies; experience is invalid, not zero')
    result = {'version': ADAPTER_VERSION, 'status': 'valid', 'e': aggregate['overall_mean'] / 2,
              'benchmark_raw_mean': aggregate['overall_mean'], 'benchmark_raw_scale': [0, 2],
              'benchmark_summary': aggregate, 'rl_normalization': 'e = benchmark_raw_mean / 2',
              'same_simulator_thread': True, 'offline_judge_calls': 0,
              'ledger_path': str(folder), 'ledger_sha256': digest(folder / 'records.json'),
              'public_dialogue_sha256': digest(public_path), 'provenance': source}
    if directory is not None:
        path = Path(directory) / 'experience.json'
        if path.exists():
            _require(json.loads(path.read_text()) == result, 'Persisted experience differs; use a fresh run')
        else:
            atomic(path, result)
    return result
