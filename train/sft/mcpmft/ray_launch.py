"""Ray reserves whole selected nodes; torchrun runs the existing Trainer unchanged.

The default path only prints a plan. It never imports Ray or connects to a cluster.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import time


def training_environment(launch):
    env = os.environ.copy()
    extra = launch.get("env_vars", {})
    if "CUDA_VISIBLE_DEVICES" in extra:
        raise ValueError("launch.env_vars must preserve Ray's CUDA_VISIBLE_DEVICES")
    env.update(extra)
    python = Path(launch["python"])
    if python.is_absolute():
        env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = launch["project_dir"] + os.pathsep + env.get("PYTHONPATH", "")
    libraries = launch.get("library_paths", [])
    if libraries:
        for path in libraries:
            if not Path(path).is_dir():
                raise FileNotFoundError(f"Training runtime library directory missing: {path}")
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*libraries, env.get("LD_LIBRARY_PATH", "")])
    env["OMP_NUM_THREADS"] = str(launch["omp_num_threads"])
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
    if launch.get("nccl_socket_ifname"):
        env["NCCL_SOCKET_IFNAME"] = launch["nccl_socket_ifname"]
    if launch.get("nccl_ib_disable"):
        env["NCCL_IB_DISABLE"] = "1"
    return env


def selected_nodes(nodes, ips, gpus_per_node):
    if len(ips) != len(set(ips)) or not ips:
        raise ValueError("ray_node_ips must contain distinct node IPs")
    result = []
    for ip in ips:
        matches = [n for n in nodes if n.get("Alive") and n.get("NodeManagerAddress") == ip]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one live Ray node at {ip}; found {len(matches)}")
        node = matches[0]
        if node.get("Resources", {}).get("GPU") != gpus_per_node:
            raise RuntimeError(f"{ip} must advertise exactly {gpus_per_node} GPUs")
        result.append(node)
    return result


def build_plan(project, config_paths, overrides):
    launch = project.launch
    ips = launch.ray_node_ips
    if not ips or len(set(ips)) != len(ips):
        raise ValueError("Set distinct launch.ray_node_ips")
    if launch.gpus_per_node < 1 or launch.ray_cpus_per_node < 1:
        raise ValueError("Ray GPU and CPU reservations must be positive")
    if launch.master_addr != ips[0]:
        raise ValueError("master_addr must equal the first selected Ray node IP")
    if not launch.ray_address or launch.ray_address in {"auto", "local"}:
        raise ValueError("Use an explicit existing Ray address; never start a local cluster")
    project_dir = Path(launch.project_dir).resolve()
    if not (project_dir / "mcpmft/train/main.py").is_file():
        raise ValueError("launch.project_dir must point to this checkout's minicpm_ft")
    training_args = []
    for path in config_paths:
        training_args.extend(["--config", str(path)])
    training_args.extend(overrides)
    nodes = []
    for rank, ip in enumerate(ips):
        command = [
            launch.python, "-m", "torch.distributed.run",
            f"--nnodes={len(ips)}", f"--nproc_per_node={launch.gpus_per_node}",
            f"--node_rank={rank}", f"--master_addr={launch.master_addr}",
            f"--master_port={launch.master_port}", "--max_restarts=0",
            "-m", "mcpmft.train.main", *training_args,
        ]
        nodes.append({"node_rank": rank, "ip": ip, "gpus": launch.gpus_per_node,
                      "command": command, "shell_display": shlex.join(command)})
    return {"execute": launch.execute, "ray_address": launch.ray_address,
            "world_size": len(ips) * launch.gpus_per_node, "nodes": nodes,
            "project_dir": str(project_dir), "output_dir": project.train.output_dir,
            "epochs": project.train.num_train_epochs,
            "save_strategy": project.train.save_strategy,
            "save_epoch_interval": project.train.save_epoch_interval,
            "readiness_file": launch.readiness_file}


class TrainingNode:
    """A short-method supervisor, so cancellation can stop the entire process group."""

    def __init__(self):
        self.process = None
        self.log = None

    def preflight(self, node_plan, project_dict, config_paths):
        import ray

        launch = project_dict["launch"]
        assigned = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
        if len(assigned) != launch["gpus_per_node"]:
            raise RuntimeError(f"Incorrect Ray GPU allocation: {assigned}")
        for path in config_paths + project_dict["data"]["manifest_paths"]:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Shared file unavailable on worker: {path}")
        for path in (project_dict["model"]["model_name_or_path"], launch["project_dir"]):
            if not Path(path).is_dir():
                raise FileNotFoundError(f"Shared directory unavailable on worker: {path}")
        python = shutil.which(launch["python"])
        if not python:
            raise FileNotFoundError(launch["python"])
        # Inspect the selected interpreter, not the Ray service's interpreter.
        probe = subprocess.run([python, "-c",
            "import json,sys,importlib,torch,transformers,accelerate,deepspeed; "
            "print(json.dumps({'torch':torch.__version__,'transformers':transformers.__version__,"
            "'deepspeed':deepspeed.__version__,'gpus':torch.cuda.device_count(),"
            "'python':sys.executable,'prefix':sys.prefix,"
            "'packages':{name:importlib.import_module(name).__file__ for name in "
            + repr(launch.get("require_env_packages", [])) + "}}))"],
            env=training_environment(launch),
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if probe.returncode:
            raise RuntimeError(f"Training environment probe failed: {probe.stderr[-3000:]}")
        environment = json.loads(probe.stdout.strip().splitlines()[-1])
        prefix = Path(environment["prefix"]).resolve()
        for package, path in environment["packages"].items():
            if not Path(path).resolve().is_relative_to(prefix):
                raise RuntimeError(f"{package} must load from {prefix}, got {path}")
        if environment["gpus"] != launch["gpus_per_node"]:
            raise RuntimeError(f"Ray reservation differs from physical visibility: {environment}")
        if environment["transformers"] != "4.51.0":
            raise RuntimeError(f"This Trainer requires transformers==4.51.0: {environment}")
        if not environment["deepspeed"].startswith("0.19."):
            raise RuntimeError(f"Compact resume checkpoints require DeepSpeed 0.19.x: {environment}")
        return {"ip": node_plan["ip"], "assigned_gpus": assigned, "environment": environment}

    def start(self, node_plan, project_dict):
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("Training process already started")
        if self.log:
            self.log.close()
        launch = project_dict["launch"]
        env = training_environment(launch)  # Retain Ray's assigned CUDA_VISIBLE_DEVICES.
        log_dir = Path(launch["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / node_plan.get('log_name', f"ray-node-{node_plan['node_rank']}.log")
        self.log = path.open("a", buffering=1)
        self.process = subprocess.Popen(node_plan["command"], cwd=launch["project_dir"],
            env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        return {"pid": self.process.pid, "log": str(path)}

    def poll(self):
        return None if self.process is None else self.process.poll()

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10)
        if self.log:
            self.log.close()


def launch(project, config_paths, overrides):
    plan = build_plan(project, config_paths, overrides)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not project.launch.execute:
        print("PLAN ONLY: no Ray connection, GPU allocation, or training process was started.")
        return 0
    from mcpmft.phase1_data import check_readiness

    check_readiness(project)
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    ray.init(address=project.launch.ray_address, ignore_reinit_error=False)
    actors = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        # Ray cancellation must enter finally so remote-node torchrun process
        # groups are stopped as well as the driver node's local subprocesses.
        raise KeyboardInterrupt(f"Training launcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        nodes = selected_nodes(ray.nodes(), project.launch.ray_node_ips, project.launch.gpus_per_node)
        actor_type = ray.remote(TrainingNode)
        for node in nodes:
            actors.append(actor_type.options(
                num_gpus=project.launch.gpus_per_node,
                num_cpus=project.launch.ray_cpus_per_node,
                scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                max_restarts=0,
                runtime_env={"env_vars": {
                    "PYTHONPATH": plan["project_dir"] + os.pathsep + os.environ.get("PYTHONPATH", ""),
                }},
            ).remote())
        project_dict = project.to_dict()
        checks = [actor.preflight.remote(node, project_dict, [str(p) for p in config_paths])
                  for actor, node in zip(actors, plan["nodes"])]
        print(ray.get(checks, timeout=project.launch.ray_ready_timeout), flush=True)
        if project.launch.projected_ce_preflight:
            if len(actors) != 1:
                raise ValueError('Projected CE preflight currently requires one node')
            node = dict(plan['nodes'][0])
            command = list(node['command'])
            boundary = command.index('mcpmft.train.main')
            ds_path = Path(project.train.deepspeed)
            if not ds_path.is_absolute():
                ds_path = Path(plan['project_dir']) / ds_path
            zero_stage = json.loads(ds_path.read_text())['zero_optimization']['stage']
            node['command'] = command[:boundary] + [
                'mcpmft.projected_ce_probe', '--report',
                str(Path(project.launch.log_dir) / 'PROJECTED_CE_PREFLIGHT.json'),
                '--zero-stage', str(zero_stage), '--skip-memory',
            ]
            node['log_name'] = 'projected-ce-preflight.log'
            print(ray.get(actors[0].start.remote(node, project_dict)), flush=True)
            while True:
                code = ray.get(actors[0].poll.remote(), timeout=30)
                if code is not None:
                    if code != 0:
                        raise RuntimeError(f'Projected CE preflight failed with code {code}')
                    break
                time.sleep(5)
            print('Projected CE PPU preflight passed; starting training.', flush=True)
        print(ray.get([a.start.remote(n, project_dict) for a, n in zip(actors, plan["nodes"])]), flush=True)
        while True:
            codes = ray.get([a.poll.remote() for a in actors], timeout=30)
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f"torchrun failed; inspect {project.launch.log_dir}: {codes}")
            if all(code == 0 for code in codes):
                return 0
            time.sleep(5)
    finally:
        for actor in actors:
            try:
                ray.get(actor.stop.remote(), timeout=30)
            except Exception:
                pass
            ray.kill(actor, no_restart=True)
        ray.shutdown()  # Disconnect this driver; the existing cluster remains running.
        signal.signal(signal.SIGTERM, previous_sigterm)
