"""Pin the native modules actually used by the RL multitask collector.

The CLI environment checks, batch reporting, and alternative Gander frontend
are independent jobs. Editing those must not invalidate a QwenFrontend-based
RL collection with turn_scoring=False. Task JSON is pinned separately.
"""
from pathlib import Path
import time

from .io import append, read, sha256_file


_AUDITED_CHANGES = set()


RUNTIME_MODULES = (
    'common.py', 'coverage.py', 'events.py', 'environment.py', 'collect.py',
    'simulator.py', 'transport.py', 'evaluate.py', 'training_runtime.py',
    'training_evaluate.py', 'training_engine.py', 'tau_engine.py',
)


def runtime_provenance(root):
    root = Path(root).resolve()
    files = [root / name for name in RUNTIME_MODULES]
    files.extend(sorted((root / 'prompts').glob('*.md')))
    # These are also read by native environment preparation.
    files.extend(root / name for name in ('configs/runtime.json', 'training/image_archives.json'))
    return {str(path): sha256_file(path) for path in files}


def verify_runtime(config):
    curriculum = config.get('curriculum') or {}
    expected = curriculum.get('multitask_runtime_sha256')
    if expected is None:
        return
    if curriculum.get('multitask_runtime_scope') == 'rl_native_modules_v1':
        current = runtime_provenance(curriculum['multitask_root'])
    else:
        current = {path: sha256_file(path) for path in expected}
    if current == expected:
        return
    if audit_only_runtime_change(config, expected, current):
        return
    if (curriculum.get('multitask_runtime_scope') == 'rl_native_modules_v1'
            and approved_runtime_change(config, expected, current)):
        return
    raise ValueError('Multitask RL runtime changed after run creation')


def audit_only_runtime_change(config, expected, current):
    """Honor a run-scoped authorization to use the user's current native code.

    Read the policy at runtime so already-persisted batch/worker configs inherit
    it. Keep input, policy-checkpoint, reward and training-code checks separate.
    The original pin is retained; later native edits are logged, not rejected.
    """
    if not config.get('run_root'):
        return False
    root = Path(config['run_root']).resolve()
    policy_path = root / 'MULTITASK_RUNTIME_POLICY.json'
    if not policy_path.is_file():
        return False
    policy = read(policy_path)
    native_root = config.get('curriculum', {}).get('multitask_root')
    if (policy.get('version') != 'multitask_runtime_policy_v1'
            or policy.get('mode') != 'audit_only'
            or policy.get('user_authorized') is not True
            or policy.get('run_root') != str(root)
            or not native_root
            or policy.get('multitask_root') != str(Path(native_root).resolve())):
        return False
    from .contracts import canonical_hash
    audit_key = (str(root), canonical_hash(policy), canonical_hash(expected),
                 canonical_hash(current))
    if audit_key not in _AUDITED_CHANGES:
        append(root / 'MULTITASK_RUNTIME_CHANGES.jsonl', {
            'at': time.time(), 'mode': 'audit_only',
            'policy_sha256': audit_key[1], 'expected': expected, 'observed': current,
            'changed_files': sorted(path for path in set(expected) | set(current)
                                    if expected.get(path) != current.get(path)),
        })
        _AUDITED_CHANGES.add(audit_key)
    return True


def approved_runtime_change(config, expected, current):
    """Accept only explicitly recorded versions for this run, including workers.

    Preserve the original immutable configs and evidence. This receipt records
    the user's approval of a mid-run code edit; it is not a blanket hash bypass.
    Later edits still require a new recorded authorization.
    """
    if not config.get('run_root'):
        return False
    root = Path(config['run_root']).resolve()
    path = root / 'RUNTIME_CHANGE_AUTHORIZATION.json'
    if not path.is_file():
        return False
    approval = read(path)
    return (
        approval.get('version') == 'explicit_runtime_change_v1'
        and approval.get('user_authorized') is True
        and approval.get('run_root') == str(root)
        and approval.get('original_runtime_sha256') == expected
        and approval.get('accepted_runtime_sha256') == current
    )
