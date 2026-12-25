"""MCP dispatcher with durable, non-replaying launch receipts.

Planning only reads the shared node inventory. Network/Docker operations are
inside explicit execution methods, never module import or plan generation.
Credentials stay in their existing private auth files and are not copied.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import time

from .runtime import ROOT, read, atomic, _exclusive

DEFAULT_NODES = Path("/cpfs_intern/users/user.lyz/.mcp/benchmark_20261105/active_nodes.json")
EXPECTED_NAMES = ("node2", "node3", "node4", "node5", "node6", "node7", "node9", "eval-node1", "eval-node2")


def load_nodes(config):
    options = config.get("docker", {})
    manifest = options.get("nodes_manifest", DEFAULT_NODES)
    if manifest is None:
        return []
    path = Path(manifest)
    value = read(path)
    if value.get('format') == 'dsw-docker-inventory-v1':
        selected = options['selected_nodes']
        active = sorted((n for n in value['nodes'] if n['active_for_rl']), key=lambda n: n['number'])
        if not active:
            return []
        if ([n['name'] for n in active] != selected or selected != [f'node{i}' for i in range(1, 9)]
                or any(n['max_processes'] != 4 for n in active)
                or options['max_processes_per_node'] != 4):
            raise ValueError('The DSW rollout requires the first eight hosts with four slots each')
        binding = Path(options['identities_manifest'])
        identities = read(binding)['nodes'] if binding.is_file() else {}
        result = []
        for n in active:
            ident = identities.get(n['name'], {'instance': n['instance']})
            if ident['instance'] != n['instance']:
                raise ValueError('Docker identity belongs to another DSW instance')
            result.append({**ident, 'name': n['name'], 'rl_max_processes': 4,
                           'max_processes': 4, 'auth_path': str(path)})
        if identities and len({n['docker_daemon_id'] for n in result}) != len(result):
            raise ValueError('Multiple Docker slots refer to the same Docker daemon')
        return result
    nodes = value["nodes"]
    names = tuple(n["name"] for n in nodes)
    if len(names) != len(set(names)) or not set(names).issubset(EXPECTED_NAMES):
        raise ValueError("Unexpected or duplicate Docker node identity")
    selected = options.get('selected_nodes', list(EXPECTED_NAMES))
    if len(selected) != len(set(selected)) or not set(selected).issubset(names):
        raise ValueError("Selected Docker nodes missing from inventory")
    nodes = [next(n for n in nodes if n['name'] == name) for name in selected]
    configured = options.get("max_processes_per_node")
    for node in nodes:
        for key in ("name", "hostname", "boot_id", "docker_daemon_id", "docker_host", "docker_binary"):
            if not node.get(key):
                raise ValueError("Incomplete frozen Docker node identity: " + key)
        maximum = int(node.get("max_processes", value.get("max_processes_per_node", 4)))
        node["rl_max_processes"] = min(maximum, int(configured)) if configured is not None else maximum
        if node["rl_max_processes"] < 1:
            raise ValueError("Node concurrency must be positive")
    return nodes


def require_nodes(config):
    nodes = load_nodes(config)
    if not nodes:
        raise RuntimeError("No backbrain sandbox is configured for execution")
    return nodes


def verify_local_identity(node):
    """Called by --execute on the target host before any task container exists."""
    if not node.get('docker_daemon_id'):
        raise RuntimeError('Run dsw_docker_preflight.py bind before using a DSW Docker host')
    if socket.gethostname() != node["hostname"]:
        raise RuntimeError("MCP endpoint resolved to a different Docker host")
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != node["boot_id"]:
        raise RuntimeError("Docker node rebooted; refresh node inventory before executing")
    result = subprocess.run([node["docker_binary"], "info", "--format", "{{.ID}}"],
                            env={**os.environ, "DOCKER_HOST": node["docker_host"]},
                            text=True, capture_output=True, timeout=30, check=True)
    if result.stdout.strip() != node["docker_daemon_id"]:
        raise RuntimeError("Docker daemon identity changed")
    return {"hostname": node["hostname"], "boot_id": node["boot_id"], "daemon_id": node["docker_daemon_id"]}


def launch_plan(config_path, task_path, branchdir, seed, branch_id, node, *, python="python3"):
    branchdir = Path(branchdir).resolve()
    if not branchdir.is_relative_to(ROOT):
        raise ValueError("Branch output must stay under RL root")
    argv = [python, "-B", "-u", "-m", "grl.runtime", "--config", str(Path(config_path).resolve()),
            "--task", str(Path(task_path).resolve()), "--output", str(branchdir), "--seed", str(int(seed)),
            "--branch-id", str(branch_id), "--node", node["name"], "--execute"]
    return {"node": node["name"], "branch_id": branch_id, "seed": int(seed), "argv": argv,
            "cwd": str(ROOT), "output": str(branchdir), "log": str(branchdir / "worker.log"),
            "network_requests": 0, "started": False}


def launch_command(plan, python="python3"):
    # This program receives data as argv; task/config paths never become Python
    # source or shell substitutions. Duplicate launch races use exclusive file.
    code = '''import json,os,pathlib,subprocess,sys,time
p=json.loads(sys.argv[1]);d=pathlib.Path(p["output"]);d.mkdir(parents=True,exist_ok=True)
with (d/"REMOTE_LAUNCH_STARTED.json").open("x") as f:
 json.dump({"at":time.time(),"node":p["node"],"branch_id":p["branch_id"]},f);f.flush();os.fsync(f.fileno())
env=dict(os.environ);env["PYTHONPATH"]=p["cwd"]+os.pathsep+env.get("PYTHONPATH","");env["PYTHONDONTWRITEBYTECODE"]="1"
with open(p["log"],"xb") as log:
 child=subprocess.Popen(p["argv"],cwd=p["cwd"],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
v={"pid":child.pid,"at":time.time(),"node":p["node"],"branch_id":p["branch_id"],"argv":p["argv"]}
with (d/"REMOTE_LAUNCH.json").open("x") as f:json.dump(v,f)
print(json.dumps(v))
'''
    return shlex.join([python, "-B", "-c", code, json.dumps(plan, ensure_ascii=False)])


async def mcp_launch(node, command):
    """No retry: an interrupted shell response may already have launched work."""
    from contextlib import AsyncExitStack
    auth = read(node.get("mcp_auth_path") or node["auth_path"])
    if auth.get('format') == 'dsw-docker-inventory-v1':
        entry = next(n for n in auth['nodes'] if n['name'] == node['name'] and n['instance'] == node['instance'])
        if entry.get('active_for_rl') is not True:
            raise PermissionError('This DSW node has been retired from RL execution')
        endpoint = entry['mcp_endpoint']
        auth = {'url': endpoint if '://' in endpoint else 'http://' + endpoint, 'token': entry['mcp_token']}
    from mcp import ClientSession
    if auth['token'] in command:
        raise ValueError('Credential must not appear in remote command')
    headers = {'Authorization': 'Bearer ' + auth['token']}
    try:
        async with asyncio.timeout(90), AsyncExitStack() as stack:
            try:
                from mcp.client.streamable_http import streamablehttp_client
            except ImportError:
                import httpx2
                from mcp.client.streamable_http import streamable_http_client
                client = await stack.enter_async_context(httpx2.AsyncClient(headers=headers, trust_env=False,
                                                                          follow_redirects=False, timeout=65))
                streams = await stack.enter_async_context(streamable_http_client(auth['url'], http_client=client))
            else:
                streams = await stack.enter_async_context(streamablehttp_client(auth['url'], headers=headers,
                                                                                timeout=20, sse_read_timeout=60))
            session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
            await session.initialize()
            result = await session.call_tool("shell_exec", {"cmd": command, "new_session": True, "timeout": 30})
            value = result.model_dump(mode="json")
        sanitized = json.loads(json.dumps(value).replace(auth["token"], "[REDACTED]").replace(auth["url"], "[REDACTED_ENDPOINT]"))
        if value.get("isError") or value.get("is_error"):
            return {"status": "ambiguous", "response": sanitized, "automatic_retry": False}
        return {"status": "response", "response": sanitized}
    except Exception as error:
        # Deliberately omit exception messages: MCP transports may embed URLs.
        return {"status": "ambiguous", "error_type": type(error).__name__, "automatic_retry": False}


class SevenNodeDispatcher:
    def __init__(self, config, config_path):
        self.config, self.config_path = config, Path(config_path)
        self.nodes = require_nodes(config)
        self.semaphores = {n["name"]: asyncio.Semaphore(n["rl_max_processes"]) for n in self.nodes}
        self.next_node = 0

    def plan(self, task_path, branchdir, seed, branch_id, node_name=None):
        if node_name:
            node = next(n for n in self.nodes if n["name"] == node_name)
        else:
            node = self.nodes[self.next_node % len(self.nodes)]
            self.next_node += 1
        return launch_plan(self.config_path, task_path, branchdir, seed, branch_id, node,
                           python=self.config.get("docker", {}).get("python", "python3"))

    async def run(self, task_path, branchdir, seed, branch_id, *, execute=False, node_name=None):
        plan = self.plan(task_path, branchdir, seed, branch_id, node_name)
        if not execute:
            return plan
        node = next(n for n in self.nodes if n["name"] == plan["node"])
        directory = Path(plan["output"])
        async with self.semaphores[node["name"]]:
            if (directory / "branch.json").exists() and (directory / "PROCESS_FINISHED.json").exists():
                return read(directory / "branch.json")
            marker = directory / "DISPATCH_STARTED.json"
            if marker.exists():
                old = read(marker)
                for key in ("branch_id", "seed", "argv"):
                    if old["plan"].get(key) != plan.get(key):
                        raise RuntimeError("Existing dispatch belongs to a different task/policy/seed")
            else:
                _exclusive(marker, {"plan": plan, "at": time.time(), "automatic_retry": False})
                response = await mcp_launch(node, launch_command(plan, self.config.get("docker", {}).get("python", "python3")))
                atomic(directory / "DISPATCH_RESULT.json", response)
                if response["status"] == "ambiguous" and not (directory / "REMOTE_LAUNCH.json").exists():
                    raise RuntimeError("Remote launch outcome ambiguous; branch must be inspected, never automatically replayed")
                if not (directory / "REMOTE_LAUNCH.json").exists():
                    raise RuntimeError("Remote process launch receipt missing; retained logs must be inspected")
            while True:
                finished = directory / 'PROCESS_FINISHED.json'
                if finished.exists():
                    if not read(finished).get('cleanup_complete'):
                        raise RuntimeError('Owned task container cleanup failed; node slot must not be reused')
                    if (directory / "branch.json").exists():
                        return read(directory / "branch.json")
                    raise RuntimeError("Rollout failed and its owned environment is finalized")
                if not (directory / "REMOTE_LAUNCH_STARTED.json").exists():
                    raise RuntimeError("No remote launch receipt; inspect dispatcher evidence before any new branch ID")
                await asyncio.sleep(float(self.config.get("docker", {}).get("poll_seconds", 3)))
