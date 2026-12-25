"""Run inside the leased NEX instance. No host Docker or host path input."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


def docker(*args, **kwargs):
    return subprocess.run(["docker", *map(str, args)], check=True, **kwargs)


def output(*args):
    return docker(*args, capture_output=True, text=True).stdout.strip()


def inventory():
    ids = output("ps", "-aq", "--no-trunc").split()
    if not ids:
        raise ValueError("No native containers")
    live = json.loads(output("inspect", *ids))
    # Preserve native creation order within identical source images.
    return sorted(live, key=lambda c: c["Created"])


def layout(c):
    return [
        c["Image"],
        c["Config"].get("WorkingDir"),
        c["Config"].get("User"),
        sorted([m["Type"], m["Destination"], m["RW"]] for m in c["Mounts"]),
    ]


def targets(c):
    cwd = c["Config"].get("WorkingDir") or "/"
    paths = {m["Destination"] for m in c["Mounts"] if m["RW"]}
    if cwd != "/":
        paths.add(cwd)
    if any(not PurePosixPath(p).is_absolute() or ".." in PurePosixPath(p).parts or p == "/" for p in paths):
        raise ValueError("Unsupported workspace directory")
    return sorted(paths)


def tree_digest(stream, *, manifest=False):
    entries = []
    with tarfile.open(fileobj=stream, mode="r|*") as archive:
        for member in archive:
            payload = None
            if member.isfile():
                with archive.extractfile(member) as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
                    payload = digest.hexdigest()
            entries.append(
                [
                    member.name,
                    str(member.type),
                    member.linkname,
                    member.mode,
                    member.uid,
                    member.gid,
                    payload,
                ]
            )
    if manifest:
        return {e[0]: e[1:] for e in entries}
    return hashlib.sha256(json.dumps(sorted(entries), separators=(",", ":")).encode()).hexdigest()


def live_digest(container, path, *, manifest=False):
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        ["docker", "cp", container + ":" + path, "-"], stdout=subprocess.PIPE, stderr=errors
    ) as proc:
        try:
            result = tree_digest(proc.stdout, manifest=manifest)
        except (OSError, tarfile.TarError) as exc:
            proc.stdout.close()
            rc = proc.wait()
            errors.seek(0)
            message = errors.read().decode(errors="replace")[-200:]
            raise ValueError(f"Cannot read {path} from {container[:12]}, docker cp {rc}: {message}") from exc
        proc.stdout.close()
        if proc.wait():
            raise ValueError("Cannot verify restored filesystem at " + path)
        return result


def overlay_roots(lines, mounts, *, actor):
    """Group changes by subtree while preserving the live Codex transport namespace."""
    paths = {line.split(" ", 1)[1]: line[0] for line in lines}
    # Imported images and workspace archives do not contain bind mount contents.
    # The independently staged original task provides the read-only source mounts.
    boundaries = set(mounts)
    roots = []
    for path in sorted(paths, key=lambda p: (p.count("/"), p)):
        if any(path == m or path.startswith(m + "/") for m in boundaries):
            continue
        if any(m.startswith(path + "/") for m in boundaries):
            continue
        # Live JVM performance counters (e.g., WebShop's Pyserini/Lucene engine)
        # rewrite /tmp/hsperfdata_<user>/<pid> continuously across containers.
        if re.fullmatch(r"/tmp/hsperfdata_[^/]+(?:/.*)?", path):
            continue
        if actor:
            # An app-server thread is reconstructed by replaying its original
            # completed RPCs. Copying a live sqlite WAL, socket, or writer lock
            # into the new server would detach that reconstructed thread.
            if re.fullmatch(r"/root/\.codex/tmp/arg0-linux(?:/.*)?", path):
                continue
            if path in {"/root", "/root/.codex", "/root/.codex/tmp", "/tmp", "/opt"}:
                continue
            home = re.fullmatch(r"/tmp/session-home-[0-9a-f]+(?:/([^/]+)(?:/.*)?)?", path)
            if home and (not home[1] or home[1] in {
                "installation_id", "sessions", "shell_snapshots", "thread-writer-locks", ".sandbox_migration",
                ".sqlite-maintenance.lock"
            } or re.fullmatch(r"(?:goals|logs|memories|queue|state|thread_history)_\d+\.sqlite(?:-wal|-shm)?", home[1])):
                continue
        if any(path.startswith(root + "/") for root in roots):
            continue
        # A 'C' parent often denotes only a changed descendant.
        if paths[path] == "C" and any(other.startswith(path + "/") for other in paths):
            continue
        roots.append(path)
    return {p: paths[p] for p in roots}


def relative_overlay(paths, *, actor):
    # A random actor suffix identifies a container instance, not a tool or file.
    if not actor:
        return {p: (p, mode) for p, mode in paths.items()}
    return {re.sub(r"^(/(?:tmp/session-home|opt/session-runtime))-([0-9a-f]+)(?=/|$)", r"\1", p): (p, mode)
            for p, mode in paths.items()}


def restore_plugin_cache(container, probe, saved, live, archived=None):
    # The packaged Codex client clones its plugin checkout into CODEX_HOME.
    # Two fresh clones can have identical worktrees and different git indexes
    # and reflogs, or only one instance may have populated the cache yet.
    # Restore or remove the captured checkout and revision marker, retaining
    # the live process's synchronization lock and its open file descriptor.
    for name in ("plugins", "plugins.sha"):
        docker("exec", "-u", "0", container, "rm", "-rf", "--", live + "/" + name)
        if archived is not None and not any(
            k == f".tmp/{name}" or k.startswith(f".tmp/{name}/") for k in archived
        ):
            continue
        with tempfile.TemporaryFile() as stream:
            docker("cp", probe + ":" + saved + "/" + name, "-", stdout=stream)
            stream.seek(0)
            docker("cp", "-a", "-", container + ":" + live, stdin=stream)


def verify_overlay(container, entry, probe):
    restored = []
    actor = bool(re.fullmatch(r"/(?:training-actor-[ab]|multitask-backend)-[0-9a-f]+", container["Name"]))
    mounts = {m["Destination"] for m in container["Mounts"]} | set(entry["paths"])
    saved = relative_overlay(overlay_roots(entry["changes"], mounts, actor=actor), actor=actor)
    current = relative_overlay(overlay_roots(output("diff", container["Id"]).splitlines(), mounts, actor=actor), actor=actor)
    for logical in sorted(saved.keys() | current.keys()):
        old, old_mode = saved.get(logical, current.get(logical))
        new, new_mode = current.get(logical, (old, None))
        if logical in current and logical in saved and old_mode == new_mode == "D":
            continue
        # Compare subtrees, including permissions and contents, in one tar stream.
        # Equal directory basenames normally agree. For renamed session roots,
        # spelling '/.' also aligns the tar root across both sandbox instances.
        if logical == "/opt/session-runtime":
            old += "/."
            new += "/."
        expected = live_digest(probe, old)
        if live_digest(container["Id"], new) == expected:
            continue
        if actor and logical == "/tmp/session-home/.tmp":
            archived = live_digest(probe, old, manifest=True)
            fresh = live_digest(container["Id"], new, manifest=True)
            different = [p for p in sorted(archived.keys() | fresh.keys()) if archived.get(p) != fresh.get(p)]
            restore_plugin_cache(container["Id"], probe, old, new, archived=archived)
            if live_digest(container["Id"], new) == expected:
                restored.append(dict(path=logical, sha256=expected, changed_entries=len(different),
                                     differences=different[:6]))
                continue
        lhs = live_digest(probe, old, manifest=True)
        rhs = live_digest(container["Id"], new, manifest=True)
        differences = [p for p in sorted(lhs.keys() | rhs.keys()) if lhs.get(p) != rhs.get(p)]
        if actor and logical == "/opt/session-runtime" and differences and all(
            re.fullmatch(r"\./__pycache__/container_response_proxy\.cpython-\d+(?:\.opt-\d+)?\.pyc", path)
            and path in lhs and path in rhs and lhs[path][0] == rhs[path][0] == str(tarfile.REGTYPE)
            for path in differences
        ):
            # The proxy imports identical source from per-instance directories;
            # compiled code embeds that directory in its filename. Install the
            # archived bytes and verify the entire runtime tree again.
            for path in differences:
                with tempfile.TemporaryFile() as stream:
                    docker("cp", probe + ":" + old + "/" + path, "-", stdout=stream)
                    stream.seek(0)
                    docker("cp", "-a", "-", container["Id"] + ":" + new + "/__pycache__", stdin=stream)
            if live_digest(container["Id"], new) == expected:
                restored.append(dict(path=logical, sha256=expected, changed_entries=len(differences),
                                     differences=differences))
                continue
        raise ValueError(f"Unrestored native state at {logical}: {differences[:3]}")
    return restored


def run(stage, mode):
    os.chdir(stage)
    containers = inventory()
    if mode == "save":
        entries = []
        paused = []
        try:
            for c in containers:
                if c["State"]["Running"] and not c["State"]["Paused"]:
                    docker("pause", c["Id"], stdout=subprocess.DEVNULL)
                    paused.append(c["Id"])
            for i, c in enumerate(containers):
                tag = f"grl-predicate-cut:{i}"
                docker("commit", "--pause=false", c["Id"], tag, stdout=subprocess.DEVNULL)
                dirs = targets(c)
                for j, path in enumerate(dirs):
                    with open(f"work-{i}-{j}.tar", "wb") as out:
                        docker("cp", c["Id"] + ":" + path + "/.", "-", stdout=out)
                entries.append(
                    dict(
                        layout=layout(c), tag=tag, paths=dirs, changes=output("diff", c["Id"]).splitlines()
                    )
                )
            Path("layout.json").write_text(json.dumps(entries))
        finally:
            for ident in reversed(paused):
                docker("unpause", ident, stdout=subprocess.DEVNULL)
        docker("save", "-o", "images.tar", *(entry["tag"] for entry in entries))
        with tarfile.open("bundle.tar", "w") as tar:
            for p in [Path("layout.json"), Path("images.tar"), *sorted(Path().glob("work-*.tar"))]:
                tar.add(p, arcname=p.name)
                p.unlink()
        return
    with tarfile.open("bundle.tar") as tar:
        for member in tar:
            if not member.isfile() or Path(member.name).name != member.name:
                raise ValueError("Invalid recovery bundle")
            with tar.extractfile(member) as src, open(member.name, "wb") as dst:
                import shutil

                shutil.copyfileobj(src, dst, 1024 * 1024)
    entries = json.loads(Path("layout.json").read_text())
    for entry in entries:
        entry["layout"][3].sort()
    if [layout(c) for c in containers] != [x["layout"] for x in entries]:
        raise ValueError("Isolated Docker topology or base image differs")
    docker("load", "-i", "images.tar", stdout=subprocess.DEVNULL)
    verified = []
    for i, (c, entry) in enumerate(zip(containers, entries)):
        # Every changed file outside a restored workspace must already agree
        # with the original committed container. Divergence invalidates the pair.
        probe = output("create", entry["tag"])
        try:
            restored = verify_overlay(c, entry, probe)
        finally:
            docker("rm", probe, stdout=subprocess.DEVNULL)
        workspaces = {}
        verified.append(dict(container=c["Name"], base=c["Image"], restored=restored, workspaces=workspaces))
        for j, p in enumerate(entry["paths"]):
            if not c["State"]["Running"]:
                raise ValueError("Writable workspace in stopped container")
            with open(f"work-{i}-{j}.tar", "rb") as f:
                expected = tree_digest(f)
            workspaces[p] = expected
            if live_digest(c["Id"], p + "/.") == expected:
                continue
            docker(
                "exec",
                "-u",
                "0",
                c["Id"],
                "find",
                p,
                "-mindepth",
                "1",
                "-maxdepth",
                "1",
                "-exec",
                "rm",
                "-rf",
                "--",
                "{}",
                "+",
            )
            with open(f"work-{i}-{j}.tar", "rb") as f:
                docker("cp", "-a", "-", c["Id"] + ":" + p, stdin=f)
            if live_digest(c["Id"], p + "/.") != expected:
                raise ValueError("Restored business workspace differs")
    Path("restore_witness.json").write_text(json.dumps(verified))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
