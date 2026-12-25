"""Use the formal benchmark's E2E simulator and stopping rules in RL.

Install after the collector's ``worker.bind`` and before online experience.
This process-local adapter leaves frozen collector files and task environments
untouched.  The single-turn collection framework has a separate contract.
"""
from __future__ import annotations

import ast
import builtins
import copy
import dis
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import types

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / 'benchmark/CVPR-2027/CVPR-becnhmark'
VERSION = 'grl-benchmark-e2e-lifecycle-v2'
SEMANTIC_PROMPTS = ('simulator_system.md', 'host_decide.md', 'host_generate.md', 'host_verify.md')


def _root(value=None):
    root = Path(value or DEFAULT_ROOT).resolve()
    if root.name == 'src':
        root = root.parent
    if not (root / 'vendor/gander_e2e/gander_e2e/runtime.py').is_file():
        raise ValueError('Formal benchmark runtime is unavailable: ' + str(root))
    return root


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _definition(path, name, owner=None):
    body = ast.parse(Path(path).read_text()).body
    if owner:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
    return copy.deepcopy(next(node for node in body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name))


def _compile(path, name, namespace, owner=None):
    node = _definition(path, name, owner)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def _same_definition(first, second, name, owner=None):
    _require(ast.dump(_definition(first, name, owner), include_attributes=False)
             == ast.dump(_definition(second, name, owner), include_attributes=False),
             'Collector native boundary differs from benchmark: ' + (owner + '.' if owner else '') + name)


def _audit_global_dependencies(*definitions):
    """Fail at installation for unresolved globals, including nested code.

    Reusing a class AST does not execute its method bodies.  A constructor-only
    smoke test therefore cannot detect missing dependencies in async phases.
    Inspect every method and nested function/comprehension before any episode.
    """
    def instructions(code):
        yield from dis.get_instructions(code)
        for value in code.co_consts:
            if isinstance(value, types.CodeType):
                yield from instructions(value)
    audit = {}
    for definition in definitions:
        members = [(definition.__name__, definition)] if isinstance(definition, types.FunctionType) else vars(definition).items()
        for name, function in members:
            if isinstance(function, (classmethod, staticmethod)):
                function = function.__func__
            if not isinstance(function, types.FunctionType):
                continue
            names = sorted({item.argval for item in instructions(function.__code__)
                            if item.opname == 'LOAD_GLOBAL'})
            missing = [name for name in names if name not in function.__globals__
                       and not hasattr(builtins, name)]
            identity = name if isinstance(definition, types.FunctionType) else definition.__name__ + '.' + name
            _require(not missing, 'Unresolved benchmark globals in ' + identity + ': ' + ', '.join(missing))
            audit[identity] = names
    return audit


def provenance(benchmark_root=None):
    root = _root(benchmark_root)
    vendor = root / 'vendor/gander_e2e'
    files = ['gander_e2e/runtime.py', 'gander_e2e/simulator_protocol.py',
             'gander_e2e/user_completion.py', 'gander_e2e/ordinary_coverage.py',
             'gander_e2e/interaction_experience.py',
             'vendor/gander_sim/e2e_v6/simulator.py',
             'vendor/gander_sim/e2e_v6/runner.py', 'vendor/gander_sim/e2e_v6/state.py',
             'vendor/gander_sim/e2e_v6/contracts.py', 'vendor/gander_sim/e2e_v6/native_collection.py']
    return {'adapter_version': VERSION, 'benchmark_root': str(root),
            'scope': 'e2e_collection_only', 'native_requires_optional_interaction': False,
            'user_completion_requires': ['initial_delivery', 'main_delivery', 'extra_ordinary_delivery'],
            'optional_coverage_failure_is_technical_error': False,
            'source_sha256': {str((vendor / name).relative_to(root)): _digest(vendor / name) for name in files},
            'prompt_sha256': {name: _digest(vendor / 'prompts/e2e_v6' / name) for name in SEMANTIC_PROMPTS}}


def _load_protocol(path):
    # Relative ordinary_coverage import intentionally resolves to the collector
    # module, whose complete bytes have already been checked against benchmark.
    name = 'gander_e2e._grl_benchmark_protocol_' + _digest(path)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def _unwrap(cls, name):
    _require(cls.__name__ == name and cls.__module__.endswith('.host_user_simulator_v3_min3.' + {
        'MinimumNodesState': 'minimum_nodes', 'HostRunner': 'simulator',
        'ScriptedWaitAdapter': 'lifecycle'}[name]), 'Unexpected collector overlay: ' + str(cls))
    _require(len(cls.__bases__) == 1, 'Collector overlay has multiple bases')
    return cls.__bases__[0]


def install_benchmark_lifecycle(runtime, *, pipeline, benchmark_root=None, expected_provenance=None):
    """Install without service calls, environment creation, or accelerator use."""
    root = _root(benchmark_root)
    metadata = provenance(root)
    if expected_provenance is not None:
        _require(expected_provenance == metadata, 'Pinned benchmark lifecycle source/prompt contract changed')
    if getattr(runtime, '_grl_benchmark_lifecycle', None):
        _require(runtime._grl_benchmark_lifecycle['provenance'] == metadata,
                 'Lifecycle runtime policy changed after installation')
        return runtime._grl_benchmark_lifecycle
    _require(not getattr(runtime, '_grl_benchmark_experience', None),
             'Install benchmark lifecycle before online experience')
    _require(pipeline in {'e2e', 'single'}, 'Unknown collection pipeline: ' + str(pipeline))
    prior_manifest = runtime.runtime_manifest
    if pipeline == 'single':
        record = {'status': 'not_applicable', 'pipeline': pipeline,
                  'reason': 'single_framework_keeps_its_formal_single_turn_contract', 'provenance': metadata}
        runtime._grl_benchmark_lifecycle = record
        runtime.runtime_manifest = lambda: {**prior_manifest(), 'rl_collection_lifecycle': record}
        return record

    vendor = root / 'vendor/gander_e2e'
    official = vendor / 'gander_e2e/runtime.py'
    original_state = _unwrap(runtime.EpisodeState, 'MinimumNodesState')
    original_runner = _unwrap(runtime.Runner, 'HostRunner')
    training_adapter = _unwrap(runtime.LiveAdapter, 'ScriptedWaitAdapter')
    _require(training_adapter.__name__ == 'TrainingAdapter', 'Training safety adapter is missing')
    collector_runtime = Path(runtime.__file__)
    for name in ('pending_scheduled_input', 'dialogue_consumed_and_idle'):
        _same_definition(collector_runtime, official, name)
    _same_definition(collector_runtime, official, 'finish_collection', 'LiveAdapter')
    checked = {}
    for name, relative in (
        ('gander_e2e.user_completion', 'gander_e2e/user_completion.py'),
        ('gander_e2e.ordinary_coverage', 'gander_e2e/ordinary_coverage.py'),
        ('gander_sim.e2e_v6.state', 'vendor/gander_sim/e2e_v6/state.py'),
        ('gander_sim.e2e_v6.contracts', 'vendor/gander_sim/e2e_v6/contracts.py'),
        ('gander_sim.e2e_v6.native_collection', 'vendor/gander_sim/e2e_v6/native_collection.py')):
        module = importlib.import_module(name)
        actual, expected = _digest(module.__file__), _digest(vendor / relative)
        _require(actual == expected, 'Collector foundational protocol differs from benchmark: ' + name)
        checked[name] = actual
    _require(original_state is sys.modules['gander_e2e.user_completion'].EpisodeState,
             'Unexpected EpisodeState below collector overlay')
    runner_module = importlib.import_module('gander_sim.e2e_v6.runner')
    _require(original_runner is runner_module.Runner, 'Unexpected Runner below collector overlay')
    # Use the actual current benchmark Runner, including its pre-delivery and
    # loop experience hooks.  All dependency imports remain collector-owned.
    runner_namespace = dict(vars(runner_module))
    runner = _compile(vendor / 'vendor/gander_sim/e2e_v6/runner.py', 'Runner', runner_namespace)
    protocol = _load_protocol(vendor / 'gander_e2e/simulator_protocol.py')
    from .benchmark_experience import load_contract
    experience = load_contract(root)
    namespace = dict(vars(runtime))
    # Bind every simulator symbol imported by the formal runtime explicitly.
    # The old collection runtime does not import public_wake_event or
    # runtime_prompt_policy, even though the newer benchmark classes use them.
    simulator_module = importlib.import_module('gander_sim.e2e_v6.simulator')
    for name in ('Simulator', 'parse_phase_json', 'public_wake_event', 'runtime_prompt_policy'):
        _same_definition(simulator_module.__file__, vendor / 'vendor/gander_sim/e2e_v6/simulator.py', name)
        namespace[name] = getattr(simulator_module, name)
    namespace.update(HostProtocol=protocol.HostProtocol, HOST_PROTOCOL_VERSION=protocol.VERSION,
                     experience=experience,
                     HOST_PROMPTS=('host_decide.md', 'host_generate.md', 'host_verify.md', *experience.PROMPT_NAMES))
    # ServiceTurnClient already has the collector's drain-on-close protection.
    # The benchmark subclass keeps exactly the native USER receipts/ref mapping.
    service = _compile(official, 'E2EServiceTurnClient', namespace)
    _compile(official, 'parse_semantic_object', namespace)
    official_simulator = _compile(official, 'E2ESimulator', namespace)
    dependency_audit = _audit_global_dependencies(service, official_simulator, runner, protocol.HostProtocol,
        *(namespace[name] for name in ('parse_semantic_object', 'parse_phase_json',
                                      'public_wake_event', 'runtime_prompt_policy')))
    prompt_root = vendor / 'prompts/e2e_v6'

    class BenchmarkSimulator(official_simulator):
        def validate_runtime_policy(self):
            # The old immutable environment snapshot predates host_* prompts.
            # Bind to the explicit benchmark contract instead of claiming the
            # old snapshot contains these new bytes.  turn() rechecks each hash.
            _require(provenance(root) == metadata, 'Benchmark lifecycle source changed after installation')
            names = (*SEMANTIC_PROMPTS, *experience.PROMPT_NAMES)
            hashes = {name: _digest(prompt_root / name) for name in names}
            policy = {'version': VERSION, 'lifecycle_policy': runtime.POLICY_VERSION,
                      'host_protocol': protocol.VERSION, 'system_prompt_sha256': hashes['simulator_system.md'],
                      'phase_prompt_sha256': hashes, 'benchmark_lifecycle': metadata,
                      'interaction_experience': {'version': experience.VERSION, 'scale': [0, 2],
                          'phases': ['CLASSIFY', 'SCORE'], 'same_simulator_thread': True}}
            _require(not self.state.data['thread_id'] or
                     self.state.data.get('simulator_boundary_policy') == policy,
                     'Cannot resume a simulator thread with changed lifecycle policy')
            self.prompt_root, self.prompt_policy = prompt_root, policy
            return policy

        async def score_pending_public_replies(self):
            # Reuse the existing RL experience session/ledger.  Its durable
            # per-reply deduplication makes official Runner and decide hooks
            # safe together with install_online_experience's wrapper.
            _require(getattr(runtime, '_grl_benchmark_experience', None) is not None,
                     'Benchmark lifecycle requires online experience installation')
            from .benchmark_experience import _session
            await _session(self, runtime, root).score_pending_public_replies()

    runtime.EpisodeState = original_state
    runtime.Runner = runner
    runtime.LiveAdapter = training_adapter
    runtime.E2EServiceTurnClient = service
    runtime.E2ESimulator = BenchmarkSimulator
    runtime.HostProtocol = protocol.HostProtocol
    importlib.import_module('gander_snapshot.service_turn').PROMPTS = prompt_root
    record = {'status': 'installed', 'pipeline': pipeline, 'provenance': metadata,
              'collector_foundation_sha256': checked,
              'native_adapter_ast_matches_benchmark': True,
              'official_method_global_dependencies': dependency_audit,
              'removed_overlay': 'host_user_simulator_v3_min3',
              'environment_and_training_safety_adapter_preserved': True,
              'simulator_and_runner': 'exact_benchmark_definitions_with_pinned_prompt_and_rl_experience_adapters'}
    runtime._grl_benchmark_lifecycle = record
    def manifest():
        old = prior_manifest()
        # Retain frozen source provenance, but do not describe removed min3
        # wrappers as the effective policy of this new process.
        return {**{key: value for key, value in old.items() if key not in
                   {'host_user_simulator', 'minimum_dialogue_policy', 'collection_lifecycle_policy'}},
                'collection_lifecycle_policy': runtime.POLICY_VERSION,
                'rl_collection_lifecycle': record}
    runtime.runtime_manifest = manifest
    return record
