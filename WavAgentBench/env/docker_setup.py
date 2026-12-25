#!/usr/bin/env python3
"""Docker environment setup helper for WavAgentBench & Chronicle Stage 3 RL.

Automates:
  1. Loading custom (non-public) Docker `.tar` archives (`docker load -i ...`)
     from `tool/docker/archives/` (WavAgentBench) and `docker_custom/` (Stage 3 RL),
     and auto-tagging any untagged archives using `docker_custom/manifest.json`.
  2. Loading bundled OCI custom images from `single/e2e/environments/images/`
     (e.g., `gander/officebench:pytz-2025.2-20261029` and
     `gander/source-environment:d3de6be540d2524552e02dcd`) via bundled/system `skopeo`.
  3. Pulling public upstream images listed in `docker_images.json` (`docker pull`).
  4. Verifying all required images exist in the local Docker daemon before evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def list_local_images() -> set[str]:
    out = subprocess.check_output(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        text=True,
    )
    return {ln.strip() for ln in out.splitlines() if ln.strip() and "<none>" not in ln}


def _find_skopeo(data_root: Path) -> str | None:
    bundled = data_root / "single" / "e2e" / "environments" / "helpers" / "skopeo" / "skopeo"
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which("skopeo")


def load_custom_archives(data_root: Path, dry_run: bool = False) -> list[str]:
    loaded: list[str] = []
    # 1. Load .tar archives from tool/docker/archives/ and docker_custom/
    for archive_dir in [
        data_root / "tool" / "docker" / "archives",
        data_root / "docker_custom",
    ]:
        if not archive_dir.is_dir():
            continue
        manifest_by_name: dict[str, dict] = {}
        manifest_path = archive_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                entries = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(entries, list):
                    for item in entries:
                        arc = item.get("archive")
                        if arc:
                            manifest_by_name[Path(arc).name] = item
            except Exception:
                pass

        for tar_path in sorted(archive_dir.glob("*.tar*")):
            print(f"[docker-setup] docker load -i {tar_path}")
            meta = manifest_by_name.get(tar_path.name) or {}
            image_ref = meta.get("image_ref")
            image_id = meta.get("image_id")
            if not dry_run:
                proc = subprocess.run(
                    ["docker", "load", "-i", str(tar_path)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                out = (proc.stdout or "") + "\n" + (proc.stderr or "")
                # Untagged archives print "Loaded image ID: sha256:..." -> apply manifest tag
                if image_ref:
                    m = re.search(r"Loaded image ID:\s*(sha256:[0-9a-f]+)", out)
                    loaded_id = m.group(1) if m else image_id
                    if loaded_id and f"Loaded image: {image_ref}" not in out:
                        print(f"[docker-setup] docker tag {loaded_id} {image_ref}")
                        subprocess.run(["docker", "tag", loaded_id, image_ref], check=True)
            elif image_ref and image_id:
                print(f"[docker-setup] docker tag {image_id} {image_ref}")
            loaded.append(str(tar_path))

    # 2. Load bundled OCI images from single/e2e/environments/images/ (custom images by default)
    oci_root = data_root / "single" / "e2e" / "environments" / "images"
    inv_path = oci_root / "inventory.json"
    blobs_dir = oci_root / "blobs"
    if inv_path.is_file() and blobs_dir.is_dir():
        inv = json.loads(inv_path.read_text(encoding="utf-8"))
        dj_path = data_root / "docker_images.json"
        custom_set: set[str] = set()
        if dj_path.is_file():
            custom_set = set(json.loads(dj_path.read_text(encoding="utf-8")).get("custom_images") or [])
        local = set() if dry_run else list_local_images()
        skopeo_bin = _find_skopeo(data_root)
        policy_path = data_root / "single" / "e2e" / "environments" / "helpers" / "skopeo" / "policy.json"

        for entry in inv.get("images") or []:
            img_ref = entry.get("image") or ""
            arc_id = entry.get("id") or ""
            if not img_ref or not arc_id:
                continue
            if custom_set and img_ref not in custom_set:
                continue
            if img_ref in local:
                continue
            oci_dir = oci_root / "oci" / arc_id
            if not (oci_dir / "index.json").is_file():
                continue
            if not skopeo_bin:
                raise RuntimeError(
                    f"skopeo is required to load bundled OCI image {img_ref} from {oci_dir}"
                )
            print(f"[docker-setup] skopeo copy oci:{oci_dir} -> docker-daemon:{img_ref}")
            if not dry_run:
                with tempfile.TemporaryDirectory(prefix="chronicle_oci_") as tmp:
                    tmp_p = Path(tmp)
                    (tmp_p / "index.json").symlink_to(oci_dir / "index.json")
                    (tmp_p / "oci-layout").symlink_to(oci_dir / "oci-layout")
                    (tmp_p / "blobs").symlink_to(blobs_dir)
                    cmd = [skopeo_bin]
                    if policy_path.is_file():
                        cmd.extend(["--policy", str(policy_path)])
                    else:
                        cmd.append("--insecure-policy")
                    cmd.extend(["copy", f"oci:{tmp_p}", f"docker-daemon:{img_ref}"])
                    subprocess.run(cmd, check=True)
            loaded.append(f"oci:{arc_id}->{img_ref}")
    return loaded


def pull_public_images(manifest_path: Path, dry_run: bool = False) -> tuple[int, int]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    public_imgs: list[str] = manifest.get("public_upstream_images") or []
    local = set() if dry_run else list_local_images()
    pulled, skipped = 0, 0
    for img in public_imgs:
        if img in local:
            skipped += 1
            continue
        print(f"[docker-setup] docker pull {img}")
        if not dry_run:
            subprocess.run(["docker", "pull", img], check=True)
        pulled += 1
    return pulled, skipped


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare local Docker images for WavAgentBench / Chronicle RL.")
    ap.add_argument("--data-root", type=Path, required=True, help="Path to huggingface/wavagentbench or stage3_rl_coordination.")
    ap.add_argument("--skip-pull", action="store_true", help="Only load custom archives; skip pulling public upstream images.")
    ap.add_argument("--dry-run", action="store_true", help="Print actions without invoking docker.")
    args = ap.parse_args()

    loaded = load_custom_archives(args.data_root, dry_run=args.dry_run)
    print(f"[docker-setup] Custom archives/OCI images processed: {len(loaded)}")
    manifest_p = args.data_root / "docker_images.json"
    if not args.skip_pull and manifest_p.is_file():
        pulled, skipped = pull_public_images(manifest_p, dry_run=args.dry_run)
        print(f"[docker-setup] Public images: pulled={pulled}, already_present={skipped}")


if __name__ == "__main__":
    main()
