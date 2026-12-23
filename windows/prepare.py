"""Prepare a new, isolated Lab tensor worker. Run with a separate full CPython."""
import argparse
from pathlib import Path
import subprocess
import sys
import venv


def prepare(root, device):
    target = root.resolve() / "local" / "rl-env"
    if target.exists():
        raise SystemExit("Environment exists. Use ArgosLab.exe device or choose a new installation folder.")
    if not (root / "ArgosLab.exe").is_file() or sys.platform != "win32" or sys.version_info[:2] not in ((3, 12), (3, 13)):
        raise SystemExit("Choose the ArgosLab.exe folder and run with Windows Python 3.12/3.13.")
    venv.EnvBuilder(with_pip=True).create(target)
    python = target / "Scripts/python.exe"
    pip = [python, "-I", "-m", "pip", "install", "--only-binary=:all:"]
    subprocess.run([*pip, "psutil==7.1.3", "numpy==2.3.5", "tzdata==2026.6"], check=True)
    subprocess.run([*pip, "torch==2.11.0", "--index-url", "https://download.pytorch.org/whl/" + device], check=True)
    subprocess.run([python, "-I", "-c", "import torch, psutil, numpy, tzdata; print(torch.__version__)"], check=True)
    print(python)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installation", type=Path)
    parser.add_argument("--device", choices=("cpu", "cu128"), default="cpu")
    args = parser.parse_args()
    prepare(args.installation, args.device)
