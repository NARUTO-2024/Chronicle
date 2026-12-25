"""Private AWM verifier subprocess; never imports its dependencies into the engine.

Copied into the task's private engine container. The original actor/engine image,
FastAPI/MCP packages, verifier source and binary success rule stay unchanged.
"""
import hashlib
import json
import os
from pathlib import Path
import sys


def load_verifier():
    root = Path(os.environ['GANDER_AWM_VERIFIER_ROOT'])
    manifest = root/'MANIFEST.json'
    expected = os.environ['GANDER_AWM_VERIFIER_MANIFEST_SHA256']
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected:
        raise ValueError('AWM dependency manifest changed')
    audit = json.loads(manifest.read_text())
    # Shared bundle is mounted read-only; verify its complete contents at startup.
    for name, digest in audit['files'].items():
        path = root/name
        if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('AWM dependency file changed: '+name)
    source = Path('/dataset/agent_world_model/source')
    if hashlib.sha256((source/'awm/core/verify.py').read_bytes()).hexdigest() != audit['upstream_verify_sha256']:
        raise ValueError('Official AWM verifier source changed')
    sys.path[:0] = [str(root/'site'), str(source)]
    from awm.core.verify import execute_code_verifier
    return execute_code_verifier, audit


def main():
    verifier, audit = load_verifier()
    if sys.argv[1:] == ['--preflight']:
        print(json.dumps({'status':'ready','manifest_sha256':os.environ['GANDER_AWM_VERIFIER_MANIFEST_SHA256'],
            'upstream_verify_sha256':audit['upstream_verify_sha256'],
            'python':sys.version,'official_module':sys.modules['awm.core.verify'].__file__}))
        return
    packet = json.load(sys.stdin)
    if hashlib.sha256(packet['code'].encode()).hexdigest() != packet['code_sha256']:
        raise ValueError('Frozen verifier code hash changed in transport')
    result = verifier(packet['code'], packet['entrypoint'], packet['initial_db'],
                      packet['final_db'], packet.get('final_answer',''))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':main()
