"""Reuse the complete formal E2E episode while retaining native task sandboxes.

No connection or model is created here. The benchmark function is compiled
without rewriting its AST, and receives the current process-local adapters at
call time so later literal-note and native-evaluation wrappers remain active.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path

from .benchmark_lifecycle import (_audit_global_dependencies, _compile,
                                  _definition, _digest, _require, _root)

VERSION = 'grl-complete-benchmark-episode-v1'


def provenance(benchmark_root=None):
    root = _root(benchmark_root)
    vendor = root / 'vendor/gander_e2e'
    files = [vendor / 'gander_e2e/runtime.py',
             vendor / 'prompts/e2e_v6/frontend_system.md',
             root / 'src/gander_benchmark/runtime/episode.py']
    return {'version': VERSION, 'benchmark_root': str(root),
            'source_sha256': {str(p.relative_to(root)): _digest(p) for p in files},
            'episode_ast': 'unchanged formal benchmark episode',
            'frontend_prompt': 'formal benchmark frontend_system.md',
            'preserved_adapters': ['native training environments', 'RL frontend',
                                  'native task evaluation', 'owned container cleanup']}


def install_complete_episode(runtime, *, benchmark_root=None, expected_provenance=None):
    root = _root(benchmark_root)
    metadata = provenance(root)
    if expected_provenance is not None:
        _require(metadata == expected_provenance, 'Complete benchmark episode contract changed')
    prior = getattr(runtime, '_grl_complete_benchmark_episode', None)
    if prior:
        _require(prior == metadata, 'Complete episode already installed with another contract')
        return metadata
    _require(getattr(runtime, '_grl_benchmark_lifecycle', {}).get('status') == 'installed',
             'Install formal E2E lifecycle before the complete episode')
    official = root / 'vendor/gander_e2e/gander_e2e/runtime.py'
    collector = Path(runtime.__file__)
    old_class = _definition(collector, 'LiveAdapter')
    new_class = _definition(official, 'LiveAdapter')
    methods = lambda cls: {n.name: n for n in cls.body
                          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    old_methods, new_methods = methods(old_class), methods(new_class)
    _require(set(old_methods) == set(new_methods), 'Benchmark LiveAdapter method set changed')
    replaced = {'deliver', 'public_reply'}
    for name in set(new_methods) - replaced:
        _require(ast.dump(old_methods[name], include_attributes=False)
                 == ast.dump(new_methods[name], include_attributes=False),
                 'Unreviewed benchmark delivery change: ' + name)
    namespace = dict(vars(runtime))
    official_adapter = _compile(official, 'LiveAdapter', namespace)
    base = runtime.LiveAdapter

    class CompleteBenchmarkAdapter(base):
        deliver = official_adapter.deliver
        public_reply = official_adapter.public_reply

    runtime.LiveAdapter = CompleteBenchmarkAdapter
    # Compile the original episode, retaining its exact observer, shutdown,
    # experience hooks and delivery semantics. The single changed global ROOT
    # selects official prompt bytes; environment functions are still injected.
    episode_namespace = dict(vars(runtime))
    episode_namespace['ROOT'] = root / 'vendor/gander_e2e'
    original_episode = _compile(official, 'episode', episode_namespace)
    _audit_global_dependencies(original_episode, official_adapter)

    async def episode(*args, **kwargs):
        _require(provenance(root) == metadata, 'Benchmark episode source changed after installation')
        episode_namespace.update(vars(runtime))
        episode_namespace['ROOT'] = root / 'vendor/gander_e2e'
        return await original_episode(*args, **kwargs)

    episode.__wrapped__ = original_episode
    runtime.episode = episode
    runtime._grl_complete_benchmark_episode = metadata
    previous_manifest = runtime.runtime_manifest
    runtime.runtime_manifest = lambda: {**previous_manifest(),
                                        'complete_benchmark_episode': copy.deepcopy(metadata)}
    return metadata
