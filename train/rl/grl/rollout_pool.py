"""A phase-scoped 8/16-card rollout service pool; CLI defaults to a local plan.

The dedicated speech topology colocates one Thinker and Gander Talker per
policy GPU and connects to external user TTS. Older layouts reserve local
cards for speech. The context releases its own processes before updates.
No node, model, network, PPU or Docker is accessed in plan mode.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import time
import uuid

from .gander_talker import uses_gander_talker, COLOCATED_COSYVOICE
from .training import DEFAULT_CONFIG, ROOT, add_framework_path, load_config


ASR_SCRIPT = "/cpfs_intern/users/user.lyz/Omni-Interaction-Agent/fdv3-scripts/backbrain/asr_sidecar.py"
ASR_MODEL = "/cpfs_intern/users/user.lyz/checkpoint/faster-whisper-large-v3"


def sidecar_attempt_command(sidecar):
    """Keep immutable TTS receipts separate for every service restart."""
    command = list(sidecar['command'])
    if '--audit-dir' not in command:
        return command
    index = command.index('--audit-dir') + 1
    base = Path(command[index])
    attempt = base / 'starts' / uuid.uuid4().hex
    attempt.mkdir(parents=True, exist_ok=False)
    command[index] = str(attempt)
    return command


def owned_descendants(parents):
    """Snapshot PID/start-time identities before model parents can exit."""
    table = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().split(') ', 1)[1].split()
            table[int(path.name)] = (int(fields[1]), fields[19])
        except (OSError, ValueError, IndexError):
            continue
    owned = set(parents)
    while True:
        children = {pid for pid, (parent, _) in table.items() if parent in owned}
        if children.issubset(owned):
            break
        owned.update(children)
    return {pid: table[pid][1] for pid in owned - set(parents) if pid in table}


def signal_owned_descendants(identities, sig):
    for pid, start in identities.items():
        try:
            fields = Path('/proc', str(pid), 'stat').read_text().split(') ', 1)[1].split()
            if fields[19] == start and fields[0] != 'Z':
                os.kill(pid, sig)
        except (OSError, ValueError, IndexError):
            continue


def make_plan(config_path, checkpoint, policy_version):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    checkpoint = str(Path(checkpoint).resolve())
    training_path = Path(config.get("training_config", str(DEFAULT_CONFIG)))
    if not training_path.is_absolute():
        training_path = config_path.parent / training_path
    training = load_config(training_path)
    launch = copy.deepcopy(training["launch"])
    ips = launch["ray_node_ips"]
    if len(ips) not in (1, 2) or len(set(ips)) != len(ips) or launch["gpus_per_node"] != 8:
        raise ValueError("Rollout pool requires one or two distinct eight-card nodes")
    world_size = len(ips) * launch["gpus_per_node"]
    if any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in policy_version):
        raise ValueError("policy_version must be a safe run-directory component")
    root = Path(config["run_root"]).resolve() / "rollout_pool" / policy_version
    runtime_config = root / "pool_config.json"
    policy_endpoints = []
    services = []
    backend = config.get('policy_backend', 'transformers')
    if backend not in {'transformers', 'native_vllm_turn'}:
        raise ValueError('Unknown rollout policy backend: ' + str(backend))
    policy_module = 'grl.vllm_policy' if backend == 'native_vllm_turn' else 'grl.policy'
    speech = config.get('speech', {})
    text_direct = speech.get('delivery_mode') == 'text_direct'
    colocated = speech.get('placement') in ('one_vllm_tts_per_policy_gpu', COLOCATED_COSYVOICE)
    external = speech.get('placement') == 'gander_talker_per_policy_gpu_external_user_cosyvoice'
    if uses_gander_talker(speech) and (not text_direct or backend != 'native_vllm_turn' or world_size != 8):
        raise ValueError('Gander policy/Talker placement requires eight native vLLM GPUs')
    if colocated and (not text_direct or backend != 'native_vllm_turn'):
        raise ValueError('Colocated TTS requires vLLM audio-in/text-out policy')
    if colocated and (float(config['vllm']['engine_options']['gpu_memory_utilization'])
                      + float(speech['cosyvoice']['gpu_memory_utilization']) > .9):
        raise ValueError('Colocated vLLM budgets must leave at least 10% GPU headroom')
    for slot in range(world_size if colocated or external else world_size - (1 if text_direct else 2)):
        ip = ips[slot // 8]
        port = 18960 + slot
        endpoint = f"http://{ip}:{port}"
        policy_endpoints.append(endpoint)
        command = [launch["python"], "-m", policy_module, "--config", str(runtime_config),
                   "--checkpoint", str(checkpoint), "--policy-version", policy_version,
                   "--host", "0.0.0.0", "--port", str(port), "--device", "cuda:0"]
        services.append({"name": f"policy-{slot}", "ip": ip, "port": port,
                         "kind": "policy", "endpoint": endpoint, "command": command})
        if colocated:
            options = speech['cosyvoice']
            tts_port = 18980 + slot
            audit = root / ('tts-' + str(slot))
            if speech['placement'] == COLOCATED_COSYVOICE:
                tts_command = [options['python'], str(ROOT/'scripts/serve_user_cosyvoice.py'),
                               '--config', str(runtime_config), '--local-port', str(tts_port)]
            else:
                tts_command = [options['python'], options['worker_script'], 'worker',
                '--port', str(tts_port), '--audit-dir', str(audit),
                '--allowed-root', speech['audio_root'], '--engine', 'vllm',
                '--seed-meta', options['en_prompt_meta'],
                '--gpu-memory-utilization', str(options['gpu_memory_utilization'])]
            services[-1]['sidecar'] = {'name': f'tts-{slot}', 'kind': 'tts',
                'ip': ip, 'port': tts_port, 'endpoint': f'http://{ip}:{tts_port}',
                'command': tts_command, 'env_vars': options.get('env_vars', {}),
                'log_path': str(root / f'tts-{slot}.log')}
    speech = config.get("speech", {})
    tts_endpoint, asr_endpoint = f"http://{ips[-1]}:18980", f"http://{ips[-1]}:18981"
    if external:
        tts_endpoint = speech['cosyvoice']['endpoint']
    elif not colocated:
        services.append({"name": "user-tts", "ip": ips[-1], "port": 18980,
                     "kind": "tts", "endpoint": tts_endpoint,
                     "command": [launch["python"], "-m", "grl.speech", "--config", str(runtime_config),
                                 "--host", "0.0.0.0", "--port", "18980"]})
    if not text_direct:
        services.append({"name": "trusted-asr", "ip": ips[-1], "port": 18981,
                         "kind": "asr", "endpoint": asr_endpoint,
                         "command": [speech.get("asr_python", launch["python"]),
                                     speech.get("asr_script", ASR_SCRIPT), "--host", "0.0.0.0",
                                     "--port", "18981", "--model", speech.get("asr_model", ASR_MODEL),
                                     "--device", "cuda", "--compute-type", "float16"]})
    else:
        asr_endpoint = None
    for service in services:
        service["shell_display"] = shlex.join(service["command"])
        service["gpu_reservation"] = 1
        service["log_path"] = str(root / (service["name"] + ".log"))
    derived = copy.deepcopy(config)
    derived["policy_endpoints"] = policy_endpoints
    derived.setdefault("speech", {}).update({"tts_endpoint": tts_endpoint, "asr_endpoint": asr_endpoint})
    if external:
        derived['speech'].update(tts_endpoints=[tts_endpoint], transport='benchmark_synthesize_v1')
    if colocated:
        colocated_tts = [s['sidecar']['endpoint'] for s in services]
        extra_tts = [str(u).rstrip('/') for u in speech.get('extra_tts_endpoints', []) if str(u).strip()]
        all_tts = colocated_tts + [u for u in extra_tts if u not in colocated_tts]
        router_port = int(speech.get('tts_router_port', 18979))
        router_endpoint = f"http://{ips[0]}:{router_port}"
        tts_endpoint = all_tts[0]
        derived['speech'].update(tts_endpoint=tts_endpoint,
            tts_endpoints=all_tts,
            tts_router_port=router_port,
            tts_router_endpoint=router_endpoint,
            transport='benchmark_synthesize_v1')
    return {"execute": False, "ray_address": launch["ray_address"], "world_size": world_size,
            "policy_version": policy_version, "checkpoint": str(checkpoint),
            "training_config": str(training_path.resolve()), "config_path": str(config_path),
            "runtime_config_path": str(runtime_config), "runtime_config": derived,
            "pool_root": str(root), "services": services, "policy_endpoints": policy_endpoints,
            "tts_endpoint": tts_endpoint, "asr_endpoint": asr_endpoint,
            "online_validation_status": "not_run", "framework_root": training["framework_root"],
            "launch": launch}


def _wait_for_port_available(port, timeout=25.0):
    """Ensure no active listener owns `port`, tolerating kernel TIME_WAIT sockets."""
    import errno
    deadline = time.monotonic() + float(timeout)
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("0.0.0.0", port))
                return
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                    raise
        time.sleep(0.5)


def _isolate_cache_env(env, slot, default_root=None):
    """Give each concurrent card/replica its own CPFS cache subdir to prevent EESTALE races."""
    for key, sub in (
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TORCH_EXTENSIONS_DIR", "torch_ext"),
    ):
        raw = env.get(key)
        if raw:
            base = Path(raw)
        elif default_root is not None:
            base = Path(default_root) / sub
        else:
            continue
        target = base if base.name == slot else (base / slot)
        target.mkdir(parents=True, exist_ok=True)
        env[key] = str(target)


class ServiceNode:
    """Ray actor supervising exactly one child process group on its assigned card."""
    def __init__(self):
        self.process = None
        self.log = None
        self.sidecar_process = None
        self.sidecar_log = None

    def placement(self):
        import ray
        context = ray.get_runtime_context()
        return {'node_id': context.get_node_id(),
                'gpu_ids': context.get_accelerator_ids().get('GPU', [])}

    def start(self, service, launch, framework_root):
        import ray
        import subprocess
        from .training import add_framework_path
        add_framework_path({"framework_root": framework_root})
        from mcpmft.ray_launch import training_environment
        assigned = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        if len(assigned) != 1:
            raise RuntimeError(f"Rollout service needs exactly one reserved card: {assigned}")
        if self.process is not None:
            raise RuntimeError("A service actor may start its child only once")
        # Avoid claiming an older service's port as this model's readiness, while
        # tolerating TCP TIME_WAIT sockets left by an immediately preceding batch.
        _wait_for_port_available(service["port"], timeout=25.0)
        env = training_environment(launch)
        slot = str(service.get("name") or f"pid-{os.getpid()}")
        env["GRL_SERVICE_SLOT"] = slot
        _isolate_cache_env(env, slot, default_root=Path(service["log_path"]).parent / "cache")
        path = Path(service["log_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        self.log = path.open("a", buffering=1)
        # Stagger concurrent single-host vLLM workers slightly to avoid TCPStore ephemeral-port EADDRINUSE races.
        stagger_s = 1.25 * (int(service["port"]) % 8)
        if stagger_s > 0:
            time.sleep(stagger_s)
        max_policy_attempts = 3 if service.get("sidecar") else 1
        for attempt in range(max_policy_attempts):
            if attempt > 0:
                self.log.write(f"\n[rollout_pool] Retrying policy startup (attempt {attempt + 1}/{max_policy_attempts}) after transient exit\n")
                self.log.flush()
                time.sleep(2.0 + attempt)
                _wait_for_port_available(service["port"], timeout=25.0)
            self.process = subprocess.Popen(service["command"], cwd=launch["project_dir"], env=env,
                                            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            if not service.get('sidecar'):
                break
            # Stabilize policy allocation before TTS profiles this same card.
            deadline = time.monotonic() + 900
            exited = False
            while True:
                if self.process.poll() is not None:
                    exited = True
                    break
                try:
                    with socket.create_connection(('127.0.0.1', service['port']), timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Policy startup exceeded colocated budget')
                    time.sleep(2)
            if not exited:
                break
            if attempt + 1 >= max_policy_attempts:
                raise RuntimeError('Policy exited before colocated TTS startup')
        if service.get('sidecar'):
            sidecar = service['sidecar']
            _wait_for_port_available(sidecar['port'], timeout=25.0)
            side_env = dict(env)
            side_env.update(sidecar['env_vars'])
            side_slot = f"tts-{slot}"
            side_env["GRL_SERVICE_SLOT"] = side_slot
            if 'TRITON_CACHE_DIR' not in side_env:
                side_env['TRITON_CACHE_DIR'] = str(Path(sidecar['log_path']).parent / 'cache' / 'triton')
            _isolate_cache_env(side_env, side_slot, default_root=Path(sidecar['log_path']).parent / 'cache')
            self.sidecar_log = Path(sidecar['log_path']).open('a', buffering=1)
            sidecar_command = sidecar_attempt_command(sidecar)
            self.sidecar_process = subprocess.Popen(sidecar_command, cwd=launch['project_dir'],
                env=side_env, stdout=self.sidecar_log, stderr=subprocess.STDOUT, start_new_session=True)
        return {"service": service["name"], "pid": self.process.pid, "assigned_gpu_ids": assigned,
                "log": str(path), 'tts_pid': self.sidecar_process.pid if self.sidecar_process else None}

    def poll(self):
        if self.sidecar_process is not None and self.sidecar_process.poll() is not None:
            return self.sidecar_process.returncode
        return None if self.process is None else self.process.poll()

    def stop(self):
        import signal
        import subprocess
        descendants = owned_descendants([p.pid for p in (self.process, self.sidecar_process) if p is not None])
        if self.sidecar_process is not None and self.sidecar_process.poll() is None:
            try:
                os.killpg(self.sidecar_process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.sidecar_process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.sidecar_process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.sidecar_process.wait(timeout=10)
        if self.sidecar_log:
            self.sidecar_log.close()
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=10)
        if self.log:
            self.log.close()
        # vLLM engines can establish a separate process group. The snapshot
        # above proves ownership even after their parent has exited.
        signal_owned_descendants(descendants, signal.SIGTERM)
        time.sleep(.5)
        signal_owned_descendants(descendants, signal.SIGKILL)
        # A driver can take a moment to release CUDA allocations after SIGKILL.
        # Wait only on processes whose original /proc start time still matches.
        deadline = time.monotonic() + 8
        while descendants:
            for pid, start in list(descendants.items()):
                try:
                    fields = Path('/proc', str(pid), 'stat').read_text().split(') ', 1)[1].split()
                    if fields[19] == start and fields[0] != 'Z':
                        continue
                except (OSError, ValueError, IndexError):
                    pass
                del descendants[pid]
            if descendants and time.monotonic() >= deadline:
                raise RuntimeError('Sampling GPU child processes are still releasing their resources')
            if descendants:
                time.sleep(.15)

        return None if self.process is None else self.process.returncode


def service_actor_order(services, placements, node_ids):
    """Bind service order to physical card order, not Ray actor startup order."""
    by_node = {}
    for index, placement in enumerate(placements):
        ids = placement['gpu_ids']
        if len(ids) != 1:
            raise ValueError('Each service actor must reserve exactly one card')
        by_node.setdefault(placement['node_id'], []).append((int(ids[0]), index))
    for entries in by_node.values():
        entries.sort()
        if [gpu for gpu, _ in entries] != list(range(8)):
            raise ValueError('Service pool must reserve physical cards 0 through 7 on each node')
    used = {}
    order = []
    for service in services:
        node = node_ids[service['ip']]
        slot = used.get(node, 0)
        order.append(by_node[node][slot][1])
        used[node] = slot + 1
    if len(order) != len(placements) or len(set(order)) != len(order):
        raise ValueError('Services and actor reservations differ')
    return order


def prepare_speech_directory(config):
    """The colocated benchmark TTS resolves its allowed root strictly at startup."""
    directory = Path(config['speech']['audio_root']).resolve()
    speech = config['speech']
    external_cache = (speech.get('placement') == 'gander_talker_per_policy_gpu_external_user_cosyvoice'
                      and directory == Path(speech['cosyvoice']['audio_root']).resolve())
    if not external_cache and not directory.is_relative_to(Path(config['run_root']).resolve()):
        raise ValueError('TTS audio directory must belong to this run')
    directory.mkdir(parents=True, exist_ok=True)
    return directory


class RolloutPool:
    def __init__(self, plan):
        self.plan = plan
        self.policy_endpoints = plan["policy_endpoints"]
        self.tts_endpoint = plan["tts_endpoint"]
        self.asr_endpoint = plan["asr_endpoint"]
        self.runtime_config_path = plan["runtime_config_path"]
        self.actors = []
        self.tts_router = None
        self.owns_ray_connection = False
        self.closed = False

    def start(self, *, timeout=1200):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        add_framework_path({"framework_root": self.plan["framework_root"]})
        from mcpmft.ray_launch import selected_nodes
        launch = self.plan["launch"]
        config = self.plan['runtime_config']
        if config['speech'].get('placement') == 'gander_talker_per_policy_gpu_external_user_cosyvoice':
            from urllib.request import urlopen
            with urlopen(self.tts_endpoint + '/health', timeout=10) as response:
                health = json.load(response)
            speech = config['speech']['cosyvoice']
            expected = [speech['replicas_per_gpu']] * speech['gpu_count']
            if (health.get('status') != 'ready' or health.get('workers') != speech['workers']
                    or sorted(health.get('workers_per_gpu', {}).values()) != expected):
                raise RuntimeError('User CosyVoice has not verified its configured workers per GPU')
        prepare_speech_directory(config)
        path = Path(self.runtime_config_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Preserve immutable run configuration, including endpoint allocation.
        encoded = json.dumps(self.plan["runtime_config"], ensure_ascii=False, indent=2)
        if path.exists():
            if json.loads(path.read_text()) != self.plan["runtime_config"]:
                raise FileExistsError(f"Policy-version pool configuration already differs: {path}")
        else:
            with path.open("x") as handle:
                handle.write(encoded)
        if not ray.is_initialized():
            ray.init(address=launch["ray_address"], ignore_reinit_error=False)
            self.owns_ray_connection = True
        try:
            nodes = selected_nodes(ray.nodes(), launch["ray_node_ips"], 8)
            node_ids = {node["NodeManagerAddress"]: node["NodeID"] for node in nodes}
            actor_type = ray.remote(ServiceNode)
            pythonpath = os.pathsep.join((str(ROOT), self.plan["framework_root"], os.environ.get("PYTHONPATH", "")))
            for service in self.plan["services"]:
                self.actors.append(actor_type.options(num_gpus=1, num_cpus=2,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node_ids[service["ip"]], soft=False),
                    max_restarts=0, runtime_env={"env_vars": {"PYTHONPATH": pythonpath}}).remote())
            placements = ray.get([actor.placement.remote() for actor in self.actors], timeout=timeout)
            order = service_actor_order(self.plan['services'], placements, node_ids)
            self.actors = [self.actors[index] for index in order]
            started = ray.get([actor.start.remote(service, launch, self.plan["framework_root"])
                               for actor, service in zip(self.actors, self.plan["services"])], timeout=timeout)
            self._wait_ready(timeout)
            event = {"policy_version": self.plan["policy_version"], "services": started,
                     "policy_endpoints": self.policy_endpoints, "tts_endpoint": self.tts_endpoint,
                     "asr_endpoint": self.asr_endpoint, "ready_at": time.time()}
            # Append restart records; never erase prior failures or allocations.
            with (path.parent / "pool_events.jsonl").open("a") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            return self
        except BaseException:
            self.close()
            raise

    def _wait_ready(self, timeout):
        import ray
        from urllib.request import urlopen
        deadline = time.monotonic() + timeout
        pending = list(self.plan["services"])
        pending.extend(s['sidecar'] for s in self.plan['services'] if s.get('sidecar'))
        speech = self.plan['runtime_config']['speech']
        expected_tensors = None
        if uses_gander_talker(speech) and speech.get('delivery_mode') != 'text_direct':
            from safetensors import safe_open
            with safe_open(Path(speech['talker_checkpoint']) / 'model.safetensors', framework='np') as weights:
                expected_tensors = sum(name.startswith('tts.') for name in weights.keys())
            if not expected_tensors:
                raise ValueError('The Gander Talker checkpoint contains no speech weights')
        is_native_vllm = self.plan['runtime_config'].get('policy_backend') == 'native_vllm_turn'
        while pending:
            statuses = ray.get([actor.poll.remote() for actor in self.actors], timeout=30)
            for service, status in zip(self.plan["services"], statuses):
                if status is not None:
                    raise RuntimeError(f"Rollout service {service['name']} exited {status}; {service['log_path']}")
            waiting = []
            for service in pending:
                try:
                    if service['kind'] == 'policy' and (expected_tensors is not None or is_native_vllm):
                        with urlopen(service['endpoint'] + '/health', timeout=2) as response:
                            health = json.load(response)
                        if (health.get('status') != 'ready' or health.get('backend') != 'native_vllm_turn'
                                or health.get('policy_version') != self.plan['policy_version']
                                or (expected_tensors is not None and health.get('gander_talker_tensors') != expected_tensors)):
                            raise RuntimeError('Unexpected Thinker or Talker on ' + service['endpoint'])
                    elif speech.get('placement') == COLOCATED_COSYVOICE and service['kind'] == 'tts':
                        with urlopen(service['endpoint'] + '/health', timeout=2) as response:
                            health = json.load(response)
                        if health.get('status') != 'ready' or health.get('workers') != 1 or health.get('model') != 'Fun-CosyVoice3-0.5B-2512':
                            raise RuntimeError('Unexpected colocated CosyVoice service on ' + service['endpoint'])
                    else:
                        with socket.create_connection((service["ip"], service["port"]), timeout=1):
                            pass
                except OSError:
                    waiting.append(service)
            pending = waiting
            if pending and time.monotonic() >= deadline:
                raise TimeoutError("Rollout services not ready: " + ", ".join(s["name"] for s in pending))
            if pending:
                time.sleep(2)
        extra_tts = [str(u).rstrip('/') for u in speech.get('extra_tts_endpoints', []) if str(u).strip()]
        if extra_tts:
            pending_extra = list(extra_tts)
            while pending_extra:
                still_waiting = []
                for ep in pending_extra:
                    try:
                        with urlopen(ep + '/health', timeout=2) as response:
                            health = json.load(response)
                        if health.get('status') != 'ready' or health.get('model') != 'Fun-CosyVoice3-0.5B-2512':
                            still_waiting.append(ep)
                    except OSError:
                        still_waiting.append(ep)
                pending_extra = still_waiting
                if pending_extra and time.monotonic() >= deadline:
                    raise TimeoutError("Remote extra CosyVoice TTS services not ready: " + ", ".join(pending_extra))
                if pending_extra:
                    time.sleep(2)
        if speech.get('tts_router_port') and speech.get('tts_endpoints'):
            from .tts_router import AtomicTTSRouterServer
            router_port = int(speech['tts_router_port'])
            _wait_for_port_available(router_port, timeout=25.0)
            self.tts_router = AtomicTTSRouterServer(
                list(speech['tts_endpoints']),
                host='0.0.0.0',
                port=router_port,
                request_timeout=float(speech.get('request_timeout_seconds', 1200)),
                max_attempts=max(12, len(speech['tts_endpoints'])),
            ).start()

    def release_policy(self, slot):
        """Release a script GPU only after all four branches and local scoring finish."""
        import ray
        actor = self.actors[slot]
        if actor is None:
            return
        ray.get(actor.stop.remote(), timeout=60)
        ray.kill(actor, no_restart=True)
        self.actors[slot] = None

    def close(self):
        if self.closed:
            return
        import ray
        if self.tts_router is not None:
            try:
                self.tts_router.close()
            except Exception:
                pass
            self.tts_router = None
        # Wait for every owned child process group to stop before releasing any
        # actor GPU reservation to the following training phase.
        failures = []
        remaining = [actor for actor in self.actors if actor is not None]
        futures = [actor.stop.remote() for actor in remaining]
        for future in futures:
            try:
                ray.get(future, timeout=45)
            except Exception as exc:
                failures.append(str(exc))
        for actor in remaining:
            ray.kill(actor, no_restart=True)
        self.actors = []
        self.closed = True
        if self.owns_ray_connection:
            ray.shutdown()
        if failures:
            raise RuntimeError("Some rollout process stops were not confirmed; do not start training: " + repr(failures))

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()


def start_pool(config_path, checkpoint, policy_version):
    """Explicit executing API; controller must close before launching training."""
    plan = make_plan(config_path, checkpoint, policy_version)
    plan["execute"] = True
    return RolloutPool(plan).start()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    plan = make_plan(args.config, args.checkpoint, args.policy_version)
    plan["execute"] = args.execute
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("PLAN ONLY: no model, Ray connection, PPU or Docker access.")
        return
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Rollout pool received signal {signum}")
    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        with RolloutPool(plan).start() as pool:
            print(json.dumps({"policy_endpoints": pool.policy_endpoints,
                              "tts_endpoint": pool.tts_endpoint, "asr_endpoint": pool.asr_endpoint}), flush=True)
            while True:
                time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
