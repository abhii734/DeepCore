"""Run Nsight Compute (ncu) on a DeepCore CUDA benchmark when ncu is installed."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def _find_ncu() -> str | None:
    found = shutil.which("ncu")
    if found is not None:
        return found
    if sys.platform == "win32":
        root = Path("C:/Program Files/NVIDIA Corporation")
        if root.exists():
            matches = sorted(root.glob("Nsight Compute */target/windows-desktop-win7-x64/ncu.exe"))
            if not matches:
                matches = sorted(root.glob("Nsight Compute */ncu.bat"))
            if matches:
                return str(matches[-1])
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--report", help="optional .ncu-rep output path")
    args = parser.parse_args(argv)

    ncu = _find_ncu()
    if ncu is None:
        print(
            "Nsight Compute (ncu) was not found on PATH. Install NVIDIA Nsight Compute "
            "and rerun this script to capture hardware roofline/occupancy metrics.",
            file=sys.stderr,
        )
        return 1

    command = [
        ncu,
        "--set",
        "full",
        "--target-processes",
        "all",
    ]
    if args.report:
        command.extend(["--export", args.report, "--force-overwrite"])
    command.extend(
        [
            sys.executable,
            "-m",
            "deepcore",
            "benchmark",
            "--backend",
            "cuda",
            "--width",
            str(args.width),
            "--batch",
            str(args.batch),
            "--warmup",
            str(args.warmup),
            "--repeat",
            str(args.repeat),
        ]
    )
    print(f"+ {' '.join(command)}", flush=True)
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
