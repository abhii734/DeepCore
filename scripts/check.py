"""Run the repository quality gates in their required order."""

from __future__ import annotations

import argparse
import shutil
import subprocess


def run(command: list[str]) -> None:
    print(f"\n+ {' '.join(command)}", flush=True)
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="also run hardware-gated CUDA checks")
    args = parser.parse_args()
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("uv is required: https://docs.astral.sh/uv/getting-started/installation/")

    sync_cmd = [uv, "sync", "--extra", "gpu"] if args.cuda else [uv, "sync"]
    run(sync_cmd)
    run([uv, "run", "ruff", "format"])
    run([uv, "run", "ruff", "check"])
    run([uv, "run", "ty", "check"])
    run([uv, "run", "pytest"])
    run([uv, "run", "deepcore", "demo"])
    if args.cuda:
        run([uv, "run", "pytest", "-m", "cuda", "--no-cov"])
        run([uv, "run", "deepcore", "demo", "--backend", "cuda"])
    print("\nAll requested checks passed.", flush=True)


if __name__ == "__main__":
    main()
