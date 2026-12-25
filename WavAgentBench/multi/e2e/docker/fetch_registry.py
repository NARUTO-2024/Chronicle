"""Resumable public GHCR transport; preserve original manifests/config/layers.

Range requests have total deadlines. Each complete blob is checked against the
upstream SHA256 before constructing an OCI layout and importing it to Docker.
Download artifacts are retained; this utility never deletes images or files.
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, BENCH, DOCKER, read, save, sha
import httpx

CACHE = ROOT / 'runs/registry_cache_20261120'
CHUNK = 4 * 1024 * 1024
ACCEPT = ', '.join(['application/vnd.oci.image.index.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.oci.image.manifest.v1+json', 'application/vnd.docker.distribution.manifest.v2+json'])


def safe_errors(exc):
    if isinstance(exc, BaseExceptionGroup):
        return [row for item in exc.exceptions for row in safe_errors(item)]
    # Our own exceptions contain digest/offset/stage only. HTTP exceptions can
    # contain signed redirect URLs, so expose only their type and status code.
    row = {'type': type(exc).__name__}
    if isinstance(exc, (RuntimeError, ValueError)) and not isinstance(exc, httpx.HTTPError):
        row['detail'] = str(exc)[:800]
    if isinstance(exc, httpx.HTTPStatusError):
        row['http_status'] = exc.response.status_code
    return [row]


class Fetcher:
    def __init__(self, node):
        self.node = node
        self.client = httpx.AsyncClient(timeout=12, follow_redirects=True,
            limits=httpx.Limits(max_connections=40, max_keepalive_connections=32))
        self.semaphore = asyncio.Semaphore(32)
        self.token = ''
        self.repository = ''

    async def json_request(self, url, **kwargs):
        last = ''
        for attempt in range(5):
            try:
                async with asyncio.timeout(25):
                    response = await self.client.get(url, **kwargs)
                    response.raise_for_status()
                    return response
            except Exception as exc:
                last = type(exc).__name__
                await asyncio.sleep(min(1 + attempt, 5))
        raise RuntimeError('registry metadata request failed: ' + last)

    async def chunk(self, descriptor, offset, count, folder):
        path = folder / str(offset)
        if path.exists() and path.stat().st_size == count:
            return path
        last = ''
        for attempt in range(8):
            try:
                async with self.semaphore:
                    async with asyncio.timeout(20):
                        url = 'https://ghcr.io/v2/' + self.repository + '/blobs/' + descriptor['digest']
                        async with self.client.stream('GET', url, headers={'Authorization': 'Bearer ' + self.token,
                            'Range': f'bytes={offset}-{offset + count - 1}', 'Accept-Encoding': 'identity'}) as response:
                            response.raise_for_status()
                            wanted = f"bytes {offset}-{offset + count - 1}/{descriptor['size']}"
                            if response.status_code == 206:
                                if response.headers.get('Content-Range') != wanted:
                                    raise ValueError('registry returned a different byte range')
                            elif not (response.status_code == 200 and offset == 0 and count == descriptor['size']):
                                raise ValueError('registry ignored partial byte range')
                            data = bytearray()
                            async for piece in response.aiter_raw():
                                data.extend(piece)
                                if len(data) >= count:
                                    break
                            if len(data) != count:
                                raise ValueError('registry returned incomplete/excess bytes')
                temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
                temporary.write_bytes(data)
                temporary.replace(path)
                return path
            except Exception as exc:
                last = 'HTTP_' + str(exc.response.status_code) if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
                await asyncio.sleep(min(attempt + 1, 5))
        raise RuntimeError(f'blob range {descriptor["digest"]} at {offset} failed: {last}')

    async def blob(self, descriptor):
        digest = descriptor['digest']
        if not digest.startswith('sha256:') or len(digest) != 71:
            raise ValueError('Only upstream SHA256 blobs are supported')
        path = CACHE / 'blobs/sha256' / digest[7:]
        path.parent.mkdir(parents=True, exist_ok=True)
        locks = CACHE / 'locks'
        locks.mkdir(exist_ok=True)
        with (locks / digest[7:]).open('a') as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.5)
            if path.exists() and path.stat().st_size == descriptor['size'] and await asyncio.to_thread(sha, path) == digest[7:]:
                return path
            folder = CACHE / 'chunks' / digest[7:]
            folder.mkdir(parents=True, exist_ok=True)
            offsets = range(0, descriptor['size'], CHUNK)
            async with asyncio.TaskGroup() as tasks:
                pending = [tasks.create_task(self.chunk(descriptor, off, min(CHUNK, descriptor['size'] - off), folder))
                           for off in offsets]
            parts = [task.result() for task in pending]
            temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            def assemble():
                checksum = hashlib.sha256()
                with temporary.open('wb') as output:
                    for part in parts:
                        data = part.read_bytes()
                        checksum.update(data)
                        output.write(data)
                if checksum.hexdigest() != digest[7:]:
                    # Retain mismatched material for inspection; never reuse it.
                    folder.rename(folder.with_name(folder.name + '.mismatch.' + uuid.uuid4().hex))
                    raise ValueError('Downloaded blob SHA256 mismatch')
                temporary.replace(path)
            await asyncio.to_thread(assemble)
            return path

    async def fetch(self, reference, output):
        if not reference.startswith('ghcr.io/'):
            raise ValueError('Only the declared public GHCR images are supported')
        repository, tag = reference[len('ghcr.io/'):].rsplit(':', 1)
        self.repository = repository
        token = await self.json_request('https://ghcr.io/token', params={'service': 'ghcr.io',
            'scope': 'repository:' + repository + ':pull'})
        self.token = token.json()['token']
        response = await self.json_request('https://ghcr.io/v2/' + repository + '/manifests/' + tag,
            headers={'Authorization': 'Bearer ' + self.token, 'Accept': ACCEPT})
        manifest = response.json()
        if 'manifests' in manifest:
            matches = [x for x in manifest['manifests'] if x.get('platform', {}).get('os') == 'linux'
                       and x.get('platform', {}).get('architecture') == 'amd64']
            if len(matches) != 1:
                raise ValueError('No unique original linux/amd64 image manifest')
            response = await self.json_request('https://ghcr.io/v2/' + repository + '/manifests/' + matches[0]['digest'],
                headers={'Authorization': 'Bearer ' + self.token, 'Accept': ACCEPT})
            manifest = response.json()
        raw = response.content
        manifest_hash = hashlib.sha256(raw).hexdigest()
        if response.headers.get('Docker-Content-Digest', 'sha256:' + manifest_hash) != 'sha256:' + manifest_hash:
            raise ValueError('Original manifest digest differs')
        descriptors = [manifest['config'], *manifest['layers']]
        (output / 'original_manifest.json').write_bytes(raw)
        status = {'status': 'downloading', 'reference': reference, 'node': self.node,
            'manifest_digest': 'sha256:' + manifest_hash, 'image_id': manifest['config']['digest'],
            'compressed_bytes': sum(x['size'] for x in descriptors), 'layers': len(manifest['layers']),
            'started': time.time()}
        save(output / 'status.json', status)
        # Every layer gets the same global per-host network bound.
        async with asyncio.TaskGroup() as tasks:
            pending = [tasks.create_task(self.blob(x)) for x in descriptors]
        paths = [task.result() for task in pending]
        configuration = read(paths[0])
        if configuration.get('architecture') != 'amd64' or configuration.get('os') != 'linux':
            raise ValueError('Loaded image platform differs')
        layout = output / 'oci'
        blobs = layout / 'blobs/sha256'
        blobs.mkdir(parents=True, exist_ok=True)
        for descriptor, path in zip(descriptors, paths):
            target = blobs / descriptor['digest'][7:]
            if not target.exists():
                target.symlink_to(path.resolve())
        (blobs / manifest_hash).write_bytes(raw)
        save(layout / 'oci-layout', {'imageLayoutVersion': '1.0.0'})
        save(layout / 'index.json', {'schemaVersion': 2, 'manifests': [{
            'mediaType': manifest['mediaType'], 'digest': 'sha256:' + manifest_hash, 'size': len(raw),
            'annotations': {'org.opencontainers.image.ref.name': 'original'}}]})
        status.update(status='downloaded_verified', downloaded_at=time.time())
        save(output / 'status.json', status)
        receipt = read(BENCH / 'environments/helpers/skopeo_receipt.json')
        executable = BENCH / receipt['executable']
        if sha(executable) != receipt['sha256']:
            raise ValueError('Pinned image importer changed')
        for name, proof in receipt['artifacts'].items():
            if sha(BENCH / name) != proof['sha256']:
                raise ValueError('Pinned importer dependency changed')
        with (output / 'import.log').open('w') as log:
            result = await asyncio.to_thread(subprocess.run, [str(executable), 'copy',
                'oci:' + str(layout) + ':original', 'docker-daemon:' + reference],
                stdout=log, stderr=subprocess.STDOUT, timeout=900)
        if result.returncode:
            raise RuntimeError('Verified local OCI import failed; inspect import.log')
        actual = json.loads(subprocess.check_output([str(DOCKER), 'image', 'inspect', reference], text=True, timeout=30))[0]
        if actual['Id'] != manifest['config']['digest']:
            raise ValueError('Imported Docker image ID differs from upstream config digest')
        status.update(status='loaded_verified', finished=time.time())
        save(output / 'status.json', status)
        return status


async def work(node, plan_path, only=None, state_name='main'):
    plan = read(plan_path)
    refs = list(dict.fromkeys(job['reference'] for job in plan['nodes'][node]
                             if job['reference'].startswith('ghcr.io/')))
    if only:
        refs = [r for r in refs if only in r]
    output = CACHE / node
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / ('status.json' if state_name == 'main' else state_name + '.status.json')
    fetcher = Fetcher(node)
    summary = {'node': node, 'status': 'loading', 'total': len(refs), 'images': {}, 'pid': os.getpid()}
    try:
        for ref in refs:
            folder = output / hashlib.sha256(ref.encode()).hexdigest()[:20]
            folder.mkdir(parents=True, exist_ok=True)
            inspection = subprocess.run([str(DOCKER), 'image', 'inspect', ref], capture_output=True, text=True, timeout=30)
            if inspection.returncode == 0:
                summary['images'][ref] = {'status': 'already_loaded', 'image_id': json.loads(inspection.stdout)[0]['Id']}
            else:
                try:
                    summary['images'][ref] = await fetcher.fetch(ref, folder)
                except Exception as exc:
                    # Exception text may contain redirected signed URLs. Do not
                    # expose it; ranges and stages are already in local evidence.
                    summary['images'][ref] = {'status': 'failed', 'errors': safe_errors(exc)}
                    save(folder / 'failure.json', {'errors': safe_errors(exc), 'at': time.time()})
            save(status_path, summary)
    finally:
        await fetcher.client.aclose()
    summary['status'] = 'finished'
    save(status_path, summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--node', required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--only')
    parser.add_argument('--state-name', default='main')
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    os.environ['DOCKER_HOST'] = 'unix:///var/docker/proxy/docker-proxy.sock'
    if args.launch:
        output = CACHE / args.node
        output.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--node', args.node, '--plan', str(args.plan)]
        command += ['--state-name', args.state_name]
        if args.only:
            command += ['--only', args.only]
        prefix = '' if args.state_name == 'main' else args.state_name + '.'
        with (output / (prefix + 'worker.log')).open('ab') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        save(output / (prefix + 'launch.json'), {'pid': child.pid, 'at': time.time()})
        print(json.dumps({'node': args.node, 'pid': child.pid, 'scope': 'verified registry transport only'}))
    else:
        asyncio.run(work(args.node, args.plan, args.only, args.state_name))
