"""Durable, append-only evidence helpers. Importing this module has no side effects."""
from __future__ import annotations

import errno
import hashlib
import importlib
import json
import os
from pathlib import Path
import time


def read(path):
    # A concurrent atomic replacement on CPFS can invalidate an open inode.
    # Reopen by path so readers see one complete version of the JSON file.
    for attempt in range(4):
        try:
            return json.loads(Path(path).read_text())
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def append(path, value):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def require_complete_candidate(candidate, failure_path, **context):
    """Preserve incomplete native output before rejecting execution or scoring."""
    if candidate.get('status') != 'ok':
        append(failure_path, {**context, 'candidate': candidate})
        raise RuntimeError('Incomplete policy generation: ' + str(candidate.get('status', 'missing_status')))
    return candidate


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def factory(reference):
    module, name = reference.split(':', 1)
    if not name.isidentifier() or name.startswith('_'):
        raise ValueError('Factory must name a public module:callable')
    result = getattr(importlib.import_module(module), name)
    if not callable(result):
        raise TypeError(reference)
    return result


def install_sft_path(project_dir):
    import sys
    path = Path(project_dir).resolve()
    if not (path / 'mcpmft/train/main.py').is_file():
        raise ValueError('sft_project must name the existing minicpm_ft directory')
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def post_json(url, payload, *, timeout=600):
    from urllib.request import Request, urlopen
    request = Request(url, data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
                      headers={'Content-Type': 'application/json'}, method='POST')
    from urllib.error import HTTPError
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        # Local policy endpoints use {"error": "..."} or FastAPI's {"detail": ...}.
        # Keep only a bounded diagnostic; payloads can contain entire conversations.
        try:
            body = json.loads(exc.read(4096))
        except (ValueError, UnicodeDecodeError):
            raise exc from None
        detail = body.get('error', body.get('detail')) if isinstance(body, dict) else None
        if isinstance(detail, str):
            exc.msg = f'{exc.msg} ({detail[:320]})'
        raise
