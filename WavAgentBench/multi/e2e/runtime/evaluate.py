"""Run original unsplit native acceptance, only after actors stop and snapshot."""
import json
import dataclasses
import importlib
import shlex
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from common import ROOT, WORKSPACE, DOCKER, read, save, sha
from environment import Docker, remap_path
import shutil


def evaluate(row, config, business):
    directory, source = Path(config['run_dir']), Path(row['directory'])
    if not (directory / 'snapshot_complete.json').is_file():
        raise RuntimeError('Native evaluation requires a completed pre-evaluation snapshot')
    if business:
        return business.rpc({'op': 'evaluate', 'termination_reason':
                             read(directory / 'collection_termination.json')['native_reason']})
    if row.get('dataset_role') == 'training':
        from training_evaluate import evaluate as training_evaluate
        return training_evaluate(row, config)
    declaration = read(source / 'environment.json')
    acceptance = read(source / 'native_acceptance.json')
    docker = Docker(directory)
    if declaration['kind'] == 'swebench_pro_v2_native':
        task_dir = remap_path(declaration['native_task_directory'])
        for path, expected in declaration.get('native_assets_sha256', {}).items():
            rp = remap_path(path)
            if rp.is_file():
                if sha(rp) != expected:
                    raise ValueError('Native verifier asset changed: ' + path)
            elif path.endswith('/tests/test_patch.patch') and 'test_patch' in acceptance:
                import hashlib
                if hashlib.sha256(acceptance['test_patch'].encode('utf-8')).hexdigest() != expected:
                    raise ValueError('Native verifier test_patch SHA256 mismatch: ' + path)
        staged_tests = directory / 'staged_tests'
        if staged_tests.exists():
            shutil.rmtree(staged_tests)
        shutil.copytree(task_dir / 'tests', staged_tests)
        if not (staged_tests / 'test_patch.patch').is_file() and 'test_patch' in acceptance:
            (staged_tests / 'test_patch.patch').write_text(acceptance['test_patch'], encoding='utf-8')
        if not (staged_tests / 'config.json').is_file():
            (staged_tests / 'config.json').write_text(json.dumps(acceptance, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        docker('cp', staged_tests, config['backend_container'] + ':/tests', timeout=300)
        command = [str(DOCKER), 'exec', config['backend_container'], '/bin/bash', '/tests/test.sh']
        with (directory / 'native_test.log').open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        reward = docker('exec', config['backend_container'], 'cat', '/logs/verifier/reward.txt').strip()
        if reward not in {'0', '1'}:
            raise ValueError('Native SWE-bench Pro reward is absent or malformed')
        return {'status': 'ok', 'task_score': float(reward), 'returncode': result.returncode,
                'native_verifier': declaration['native_verifier'], 'native_acceptance_unchanged': True}
    if declaration['kind'] == 'swebench_native':
        from native_swe import build_eval_script, require_test_execution
        root = remap_path(declaration['native_harness_root']).parent
        sys.path.insert(0, str(root))
        from swebench.harness.grading import get_eval_report
        spec = SimpleNamespace(instance_id=declaration['instance_id'], repo=declaration['repo'],
            version=declaration['source_fields']['version'],
            FAIL_TO_PASS=json.loads(acceptance['FAIL_TO_PASS']) if isinstance(acceptance['FAIL_TO_PASS'], str) else acceptance['FAIL_TO_PASS'],
            PASS_TO_PASS=json.loads(acceptance['PASS_TO_PASS']) if isinstance(acceptance['PASS_TO_PASS'], str) else acceptance['PASS_TO_PASS'])
        script = directory / 'native_eval.sh'
        helper = '/opt/multitask_native_swe.py'
        docker('cp', ROOT / 'native_swe.py', config['backend_container'] + ':' + helper)
        script.write_text(build_eval_script(acceptance, declaration['base_commit'], helper,
                                           '/opt/multitask_native_test_backups'))
        docker('cp', script, config['backend_container'] + ':/opt/multitask_native_eval.sh')
        log_path = directory / 'native_test.log'
        with log_path.open('w') as log:
            result = subprocess.run([str(DOCKER), 'exec', config['backend_container'], '/bin/bash',
                '/opt/multitask_native_eval.sh'], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        require_test_execution(log_path.read_text(errors='replace'))
        report = get_eval_report(spec, {'instance_id': spec.instance_id, 'model_name_or_path': 'qwen3.8-max',
             'model_patch': (directory / 'final_environment/candidate.diff').read_text()}, str(log_path), True)
        return {'status': 'ok', 'task_score': float(report[spec.instance_id]['resolved']),
                'native_report': report, 'returncode': result.returncode, 'native_acceptance_unchanged': True,
                'native_test_preparation': 'restore_existing_paths_archive_added_paths_v1'}
    if declaration['kind'] == 'swe_polybench_native':
        sys.path.insert(0, str(ROOT / 'vendor/SWE-PolyBench/src'))
        from poly_bench_evaluation.constants import REPO_TO_PARSER_CLASS
        from poly_bench_evaluation.scoring import instance_level_scoring
        from environment import create
        # Evaluate a fresh original image with test patch first, then actual collected diff,
        # matching native PolyBench ordering without exposing acceptance to the actors.
        name = config['backend_container'] + '-verify'
        create(docker, config['image'], name, config['container_owner'])
        config['created_containers'].append(name)
        save(directory / 'environment.json', config)
        workspace = config['workspace']
        candidate = (directory / 'final_environment/candidate.diff').read_text()
        def apply_patch(text, label):
            local = directory / ('native_' + label + '.diff')
            local.write_text(text)
            target = '/tmp/native_' + label + '.diff'
            docker('cp', local, name + ':' + target)
            commands = ['git apply -v --ignore-whitespace --reject ' + shlex.quote(target),
                        'patch --batch --fuzz=5 -p1 -f -i ' + shlex.quote(target)]
            for command in commands:
                result = subprocess.run([str(DOCKER), 'exec', '-u', 'root', '-w', workspace,
                                         name, '/bin/bash', '-c', command], capture_output=True, text=True)
                with (directory / 'native_patch.log').open('a') as out:
                    out.write(result.stdout + result.stderr)
                if result.returncode == 0:
                    return True
            return False
        generation = bool(candidate.strip())
        patched = generation and apply_patch(acceptance['test_patch'], 'test') and apply_patch(candidate, 'code')
        parsed, code = {}, None
        if patched:
            local = directory / 'native_eval.sh'
            local.write_text(acceptance['test_command'])
            docker('cp', local, name + ':/tmp/native_eval.sh')
            with (directory / 'native_test.log').open('w') as log:
                result = subprocess.run([str(DOCKER), 'exec', '-w', workspace, name,
                    '/bin/bash', '/tmp/native_eval.sh'], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
            code = result.returncode
            parser_cls = getattr(importlib.import_module('poly_bench_evaluation.parsers'),
                                 REPO_TO_PARSER_CLASS[declaration['repo']])
            parsed = parser_cls(test_content=(directory / 'native_test.log').read_text()).parse()
        def names(value):
            return json.loads(value) if isinstance(value, str) else value
        report = instance_level_scoring(declaration['instance_id'], parsed, names(acceptance['F2P']),
                                         names(acceptance['P2P']), bool(patched), generation)
        return {'status': 'ok', 'task_score': float(report.resolved), 'returncode': code,
                'native_report': dataclasses.asdict(report), 'native_acceptance_unchanged': True}
    raise ValueError('No native evaluator for ' + declaration['kind'])
