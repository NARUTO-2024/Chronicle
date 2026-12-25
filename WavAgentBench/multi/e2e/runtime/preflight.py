"""Run on each Docker host; prepare the private native tau3 engine image."""
import argparse
import importlib
import os
from pathlib import Path
import socket
import subprocess
import sys
from common import ROOT, bootstrap, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--node', required=True)
    p.add_argument('--launch', action='store_true')
    args = p.parse_args()
    directory = ROOT / 'runs/preflight' / args.node
    directory.mkdir(parents=True, exist_ok=True)
    if args.launch:
        with (directory / 'preflight.log').open('ab') as log:
            child = subprocess.Popen([sys.executable, '-u', '-B', __file__, '--node', args.node],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print({'node': args.node, 'pid': child.pid})
        return
    bootstrap()
    from environment import Docker, image, TAU_IMAGE
    state = {'node': args.node, 'host': socket.gethostname(), 'pid': os.getpid(), 'status': 'preparing'}
    save(directory / 'status.json', state)
    try:
        for module in ('httpx', 'openai', 'dashscope', 'jsonschema'):
            importlib.import_module(module)
        docker = Docker(directory)
        state['docker_id'] = docker('info', '--format', '{{.ID}}').strip()
        state['image_id'] = image(docker, TAU_IMAGE)['Id']
        state['status'] = 'ready'
    except Exception as exc:
        state.update(status='error', error_type=type(exc).__name__, error=str(exc))
    save(directory / 'status.json', state)
    print(state)


if __name__ == '__main__':
    main()
