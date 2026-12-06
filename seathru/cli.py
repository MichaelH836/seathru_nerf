"""Convenience launcher for hardware-aware SeaThru-NeRF Lite training."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from seathru.hardware import select_device


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Train the low-memory SeaThru-NeRF Lite profile, choosing a "
            "PyTorch-compatible CUDA GPU or CPU automatically."
        ),
        add_help=False,
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="hardware selection (default: auto)",
    )
    options, train_args = parser.parse_known_args(argv)
    if train_args[:1] == ["--"]:
        train_args = train_args[1:]

    device = select_device(options.device)
    if device == "cuda":
        method = "seathru-nerf-lite-legacy-cuda"
    else:
        method = "seathru-nerf-lite-cpu"

    ns_train = shutil.which("ns-train")
    if ns_train is None:
        sibling_ns_train = Path(sys.executable).with_name("ns-train")
        if sibling_ns_train.is_file():
            ns_train = str(sibling_ns_train)
    if ns_train is None:
        print(
            "Could not find `ns-train` on PATH. Activate the Nerfstudio "
            "environment before running seathru-train.",
            file=sys.stderr,
        )
        return 127

    command = [
        ns_train,
        method,
        "--machine.device-type",
        device,
        *train_args,
    ]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
