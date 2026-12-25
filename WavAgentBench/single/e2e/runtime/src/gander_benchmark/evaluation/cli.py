"""Explicit acceptance entrypoint; compiling a benchmark never invokes it."""
import argparse
import json
from pathlib import Path
from .runner import evaluate


def main(default_package_dir=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", type=Path, default=default_package_dir or Path.cwd())
    parser.add_argument("--container-id", required=True)
    parser.add_argument("--workspace", default="/")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
