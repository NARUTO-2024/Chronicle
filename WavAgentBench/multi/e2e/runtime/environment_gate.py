"""Fail-closed collection gate bound to the complete environment-check plan."""
import hashlib
import json
from pathlib import Path
from common import ROOT, read, sha

CONFIG = ROOT / 'configs/environment_check.json'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def files_current(proofs):
    return all(Path(p).is_file() and sha(p) == expected for p, expected in proofs.items())


def gate(config_path=CONFIG, *, verify_files=True):
    if not Path(config_path).exists():
        return False, 'environment check has not been configured'
    config = read(config_path)
    plan = read(config['plan'])
    if digest(plan) != config['plan_digest']:
        return False, 'environment check plan changed'
    if verify_files and not files_current(plan['bindings']):
        return False, 'collection code, manifest or environment input changed'
    passed = 0
    for node, jobs in plan['nodes'].items():
        path = Path(config['output']) / node / 'status.json'
        state = read(path) if path.exists() else {}
        if state.get('plan_digest') != config['plan_digest'] or state.get('status') != 'passed':
            return False, node + ': environment checks are incomplete or failed'
        receipts = state.get('receipts', {})
        if set(receipts) != {job['key'] for job in jobs}:
            return False, node + ': environment receipt coverage mismatch'
        for job in jobs:
            proof = receipts[job['key']]
            path = Path(proof['path'])
            if not path.exists() or sha(path) != proof['sha256']:
                return False, node + ': missing or changed environment receipt'
            result = read(path)
            if (result.get('status') != 'passed' or result.get('job_digest') != digest(job)
                    or result.get('docker_id') != state.get('docker_id')):
                return False, node + ': invalid environment receipt'
            passed += 1
    if passed != plan['samples']:
        return False, 'environment sample count mismatch'
    # The independent real rollout must also have reached native evaluation.
    if config.get('live_validation'):
        path = Path(config['live_validation']) / 'summary.json'
        result = read(path) if path.exists() else {}
        if (result.get('status') != 'record_complete' or
                result.get('native_evaluation', {}).get('status') != 'ok'):
            return False, 'independent live pipeline validation is incomplete or failed'
    if not config.get('start_after_pass'):
        return False, 'automatic collection start is not enabled'
    return True, f'all {passed} environment checks passed'


def require_ready():
    ready, reason = gate()
    if not ready:
        raise RuntimeError('Collection remains stopped: ' + reason)

