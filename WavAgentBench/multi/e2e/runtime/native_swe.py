"""Prepare native SWE tests without changing their assertions or scoring rules."""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import uuid

PATCH_READY = 'MULTITASK_NATIVE_TEST_PATCH_APPLIED'


def restore_test_paths(base, paths, backup_root):
    """Restore existing base files individually; archive files added after base.

    A single checkout containing a newly added test path fails atomically and
    leaves *all* existing candidate tests modified. Never include absent paths
    in checkout. Preserve displaced candidate files for inspection.
    """
    subprocess.run(['git', 'rev-parse', '--verify', base + '^{commit}'], check=True,
                   stdout=subprocess.DEVNULL)
    workspace = Path.cwd().resolve()
    # Some native Django images intentionally use Python 3.6.
    backup = Path(backup_root) / uuid.uuid4().hex
    records = []
    for name in paths:
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts or not relative.parts:
            raise ValueError('Unsafe native test path: ' + name)
        path = workspace / name
        path.parent.resolve().relative_to(workspace)
        exists = path.exists() or path.is_symlink()
        in_base = subprocess.run(['git', 'cat-file', '-e', base + ':' + name],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if exists:
            target = backup / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if in_base:
                if path.is_dir() or path.is_symlink():
                    raise ValueError('Unexpected native test file type: ' + name)
                shutil.copy2(path, target)
            else:
                # Keep files from prior candidate/test runs instead of deleting.
                path.rename(target)
        if in_base:
            subprocess.run(['git', 'checkout', base, '--', name], check=True)
        records.append({'path': name, 'in_base': in_base, 'archived': exists})
    backup.mkdir(parents=True, exist_ok=True)
    (backup / 'restoration.json').write_text(json.dumps(records, indent=2) + '\n')


def build_eval_script(acceptance, base, helper, backup_root):
    """Adapt preparation only; retain the exact native patch and test commands."""
    script = acceptance['eval_script']
    match = re.search(r"^git apply[^\n]*<<'([^']+)'\n(.*?)^\1$", script, re.M | re.S)
    if not match or match.group(2).strip() != acceptance['test_patch'].strip():
        raise ValueError('Native evaluation script/test patch binding mismatch')
    # Isolate the heredoc: never rewrite a command-like line inside a test patch.
    before, after = script[:match.start()], script[match.end():]
    restored = []

    def replace_checkout(line):
        if not line.startswith('git checkout '):
            return line
        tokens = shlex.split(line)
        if len(tokens) < 4 or tokens[2] != base:
            raise ValueError('Unexpected native test checkout: ' + line)
        paths = tokens[3:]
        if paths and paths[0] == '--':
            paths = paths[1:]
        if not paths or any(p.startswith('-') for p in paths):
            raise ValueError('Unexpected native test path list')
        restored.append(paths)
        command = ['python', helper, '--base', base, '--backup-root', backup_root, '--paths', *paths]
        return shlex.join(command) + ' || exit 86'

    before = '\n'.join(replace_checkout(line) for line in before.splitlines()) + '\n'
    after = '\n'.join(replace_checkout(line) for line in after.splitlines()) + '\n'
    if len(restored) != 2 or restored[0] != restored[1]:
        raise ValueError('Expected matching native pre/post test restorations')
    guarded_patch = ('if ' + match.group(0) + '\nthen\n'
                     + '  echo ' + PATCH_READY + '\nelse\n'
                     + '  echo MULTITASK_NATIVE_TEST_PATCH_FAILED >&2\n  exit 86\nfi\n')
    return before + guarded_patch + after


def require_test_execution(log):
    """Do not grade missing preparation or an interrupted test runner as zero."""
    lines = log.splitlines()
    if PATCH_READY not in lines:
        raise RuntimeError('Native test patch was not successfully applied')
    if not any('>>>>> Start Test Output' in line for line in lines):
        raise RuntimeError('Native tests did not start')
    if not any('>>>>> End Test Output' in line for line in lines):
        raise RuntimeError('Native test runner did not finish')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--backup-root', required=True)
    parser.add_argument('--paths', nargs='+', required=True)
    args = parser.parse_args()
    restore_test_paths(args.base, args.paths, args.backup_root)
