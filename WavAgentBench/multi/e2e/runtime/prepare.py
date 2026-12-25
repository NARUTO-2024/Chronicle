"""Freeze the existing 119 benchmark scripts, preserving their original splits."""
import shutil
from collections import Counter
from common import ROOT, SOURCE, read, save, sha


def main():
    manifest = read(SOURCE / 'manifest.json')
    records, hashes = [], {}
    for row in manifest['records']:
        src = SOURCE / 'scripts' / row['split'] / row['domain'] / row['candidate_id']
        dst = ROOT / 'data' / row['split'] / row['domain'] / row['candidate_id']
        dst.mkdir(parents=True, exist_ok=True)
        for path in src.iterdir():
            if path.is_file():
                dest = dst / path.name
                if dest.exists() and sha(dest) != sha(path):
                    raise ValueError('Existing input differs: ' + str(dest))
                if not dest.exists():
                    shutil.copyfile(path, dest)
                hashes[str(path)] = sha(path)
        script = read(dst / 'script.simulator.json')
        nodes = script['nodes']
        required = [n['id'] for n in nodes if n['required']]
        optional = [n['id'] for n in nodes if not n['required']]
        if len(nodes) < 4 or any(n['initiator'] != 'user' for n in nodes):
            raise ValueError('Invalid collection coverage budget: ' + row['candidate_id'])
        extensions = []
        if not optional:
            initial = next(n['id'] for n in nodes if n['trigger_source'] == 'episode_start')
            extra = {'id': 'optional_progress', 'kind': 'D', 'initiator': 'user', 'required': False,
                'after': [initial], 'tasks': [t['task_ref'] for t in script['tasks']],
                'trigger_source': 'task_in_progress',
                'trigger': 'Initial requests have been delivered; the user proactively asks for the current progress or known results of both subtasks.',
                'generation_rule': 'Naturally inquire about the current status, progress, or known blockers of each subtask without adding new tasks, modifying requirements, or assuming completion.',
                'collection_extension': True}
            nodes.append(extra)
            optional.append(extra['id'])
            extensions.append(extra['id'])
        script['node_budget'] = {'total': len(nodes), 'required': len(required), 'optional': len(optional)}
        save(dst / 'collection_script.json', script)
        records.append({'sample_id': row['candidate_id'], 'split': row['split'], 'domain': row['domain'],
                        'source_identity': row['identity'], 'directory': str(dst),
                        'script_sha256': sha(dst / 'collection_script.json'),
                        'original_script_sha256': sha(dst / 'script.simulator.json'),
                        'collection_extensions': extensions,
                        'required_nodes': required, 'optional_nodes': optional,
                        'environment_kind': read(dst / 'environment.json')['kind']})
    assert len(records) == 119 and len({r['sample_id'] for r in records}) == 119
    save(ROOT / 'manifest.json', {'dataset_role': 'benchmark', 'count': len(records),
         'source_manifest': str(SOURCE / 'manifest.json'), 'source_sha256': sha(SOURCE / 'manifest.json'),
         'counts': dict(Counter(r['split'] + '/' + r['domain'] for r in records)),
         'collection_policy': {'all_required': True, 'minimum_optional': 1, 'minimum_distinct_nodes': 4,
                               'collect_both_splits': True, 'native_acceptance': 'single_original_score'},
         'records': records, 'source_files_sha256': hashes})
    print('Frozen 119 benchmark scripts; source files and splits unchanged.')


if __name__ == '__main__':
    main()
