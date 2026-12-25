"""Plan-only by default; explicit --execute launches the existing Ray Trainer.

No Ray import, network access, PPU probe, or Docker operation occurs in plan mode.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shlex
import signal
import time

from .training import DEFAULT_CONFIG, add_framework_path, load_config


def build_plan(config, args):
    from .run_paths import validate_update_output
    validate_update_output(config, args.output_dir)
    launch = copy.deepcopy(config["launch"])
    ips = launch["ray_node_ips"]
    if len(ips) not in (1, 2) or len(set(ips)) != len(ips) or launch["gpus_per_node"] != 8:
        raise ValueError("This recipe reserves one or two distinct 8-card nodes")
    if launch["master_addr"] != ips[0]:
        raise ValueError("master_addr must be the first selected Ray node")
    if launch["ray_address"] in ("auto", "local", ""):
        raise ValueError("An explicit existing Ray address is required")
    output = str(Path(args.output_dir).resolve())
    config_path = str(Path(args.config).resolve())
    rows = str(Path(args.rows).resolve())
    # Keep logs separate from trainer output so Trainer's nonempty-output guard
    # can distinguish a fresh update from an existing completed checkpoint.
    launch["log_dir"] = output + ".launcher_logs"
    flags = ["--config", config_path, "--rows", rows, "--policy-version", args.policy_version,
             "--output-dir", output]
    for name in ("init_checkpoint", "resume_from_checkpoint", "optimizer_from"):
        if getattr(args, name, None):
            flags += ["--" + name.replace("_", "-"), str(Path(getattr(args, name)).resolve())]
    nodes = []
    for rank, ip in enumerate(ips):
        command = [launch["python"], "-m", "torch.distributed.run", f"--nnodes={len(ips)}", "--nproc_per_node=8",
                   f"--node_rank={rank}", f"--master_addr={launch['master_addr']}",
                   f"--master_port={launch['master_port']}", "--max_restarts=0", "-m", "grl.training", *flags]
        nodes.append({"node_rank": rank, "ip": ip, "gpus": 8, "command": command,
                      "shell_display": shlex.join(command)})
    project = {"launch": launch, "model": copy.deepcopy(config["model"]),
               "data": {"manifest_paths": [rows]}}
    return {"execute": bool(args.execute), "world_size": len(ips) * 8, "nodes": nodes,
            "ray_address": launch["ray_address"], "project": project,
            "config_path": config_path, "output_dir": output,
            "policy_version": args.policy_version, "rows": rows,
            "checkpoint_layers": [config["model"]["model_name_or_path"], config["frozen_checkpoint"],
                                  args.init_checkpoint or config["frozen_checkpoint"]],
            "trainable": ["llm", "audio_projection_layer"], "frozen": ["Talker", "audio_encoder"],
            "objective": config["objective"], "sampling": config["sampling"],
            "checkpointing": config.get("checkpointing", {"enabled": False}),
            "online_validation_status": "not_run"}


def execute_plan(config, plan):
    """Only reached after explicit --execute. Reuse SFT node supervision."""
    add_framework_path(config)
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
    from mcpmft.ray_launch import TrainingNode, selected_nodes

    launch = plan["project"]["launch"]
    ray.init(address=launch["ray_address"], ignore_reinit_error=False)
    actors = []
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"RL launcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        nodes = selected_nodes(ray.nodes(), launch["ray_node_ips"], launch["gpus_per_node"])
        actor_type = ray.remote(TrainingNode)
        pythonpath = os.pathsep.join((launch["project_dir"], config["framework_root"], os.environ.get("PYTHONPATH", "")))
        for node in nodes:
            actors.append(actor_type.options(num_gpus=8, num_cpus=launch["ray_cpus_per_node"],
                scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                max_restarts=0, runtime_env={"env_vars": {"PYTHONPATH": pythonpath}}).remote())
        checks = [actor.preflight.remote(node, plan["project"],
                  [plan["config_path"], str(Path(config["frozen_checkpoint"]) / "config.json")])
                  for actor, node in zip(actors, plan["nodes"])]
        print(json.dumps(ray.get(checks, timeout=launch["ray_ready_timeout"]), indent=2), flush=True)
        # Existing SFT actor uses training_environment() and preserves Ray's
        # CUDA_VISIBLE_DEVICES; this only changes the module entry point.
        print(ray.get([actor.start.remote(node, plan["project"])
                       for actor, node in zip(actors, plan["nodes"])]), flush=True)
        while True:
            codes = ray.get([actor.poll.remote() for actor in actors], timeout=30)
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f"RL torchrun failed: {codes}; logs: {launch['log_dir']}")
            if all(code == 0 for code in codes):
                return
            time.sleep(5)
    finally:
        for actor in actors:
            try:
                ray.get(actor.stop.remote(), timeout=30)
            except Exception as exc:
                print(f"Could not stop RL supervisor: {exc}", flush=True)
        signal.signal(signal.SIGTERM, previous)
        ray.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--rows", required=True)
    parser.add_argument("--policy-version", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--optimizer-from")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    plan = build_plan(config, args)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        execute_plan(config, plan)
    else:
        print("PLAN ONLY: no Ray connection, PPU access, Docker access or training process.")


if __name__ == "__main__":
    main()
