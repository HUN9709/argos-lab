"""Build a side-by-side, relocatable x64 Windows Lab from a clean CPython installation."""
import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

LAB = Path(__file__).resolve().parents[1]

QUOTE_HOST = (
    "app/__init__.py", "app/argos_lab_dataset_host.py", "app/argos_lab_quotes.py",
    "app/argos_history_kiwoom.py", "app/argos_keys.py", "app/argos_us_keys.py",
    "app/argos_modules.py", "app/argos_scope.py", "modules/argos-data/kiwoom.py",
    "modules/argos-data/kiwoom_us.py", "modules/argos-data/alpaca_us.py",
    "modules/argos-controller/scope.py",
)


def copy(src, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, out)


def runtime(out):
    base = Path(sys.base_prefix)
    ver = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    for name in ("python.exe", "python3.dll", ver, "LICENSE.txt", "vcruntime140.dll", "vcruntime140_1.dll"):
        copy(base / name, out / name)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "site-packages", "test", "tests", "idlelib",
                                    "tkinter", "turtledemo", "sitecustomize.py",
                                    "usercustomize.py", "_test*", "_tkinter.pyd", "tcl*.dll", "tk*.dll")
    for folder in ("DLLs", "Lib"):
        shutil.copytree(base / folder, out / folder, ignore=ignore)
    zone = importlib.util.find_spec("tzdata")
    if zone is None:
        raise SystemExit("Install tzdata in the build environment.")
    tz = Path(zone.origin).parent
    dest = out / "Lib/site-packages"
    shutil.copytree(tz, dest / "tzdata", ignore=ignore)
    for dist in tz.parent.glob("tzdata-*.dist-info"):
        shutil.copytree(dist, dest / dist.name)
    subprocess.run([out / "python.exe", "-I", "-B", "-c",
                    "import ssl, sqlite3, zoneinfo, ensurepip, venv; ensurepip.version(); zoneinfo.ZoneInfo('America/New_York')"],
                   check=True, cwd=out, env=clean_env())


def clean_env():
    return {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive", "TEMP", "TMP", "USERPROFILE")
            if k in os.environ}


def build(target, *, quotes=None):
    if os.name != "nt" or sys.maxsize <= 2**32 or sys.version_info < (3, 12):
        raise SystemExit("Use x64 CPython 3.12+ for Windows.")
    target = target.resolve()
    if target.exists():
        raise SystemExit("Use an empty new version path. Existing installs are kept for rollback.")
    target.parent.mkdir(parents=True, exist_ok=True)
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "ArgosLab"
        out.mkdir()
        runtime(out / "runtime")
        copy(LAB / "windows/start.py", out / "start.py")
        copy(LAB / "windows/prepare.py", out / "prepare.py")
        if quotes is not None:
            for rel in QUOTE_HOST:
                copy(quotes.resolve() / rel, out / rel)
            subprocess.run([out / "runtime/python.exe", "-I", "-B", "-c",
                            "import sys;sys.path.insert(0,sys.argv[1]);"
                            "from app.argos_lab_dataset_host import open_bridge", out],
                           check=True, cwd=tmp, env=clean_env())
        for pattern in ("argos_research_lab/*.py", "argos_research_lab/tray/*.py",
                        "argos_research_lab/ui/*.html", "argos_research_lab/ui/*.js",
                        "argos_research_lab/ui/*.css", "projects/AGENTS.md", "README.md", "DEVELOPMENT.md",
                        "RL_ALGORITHM_GUIDE.md", "ENVIRONMENTS.md", ".python-version",
                        "pyproject.toml", "requirements.txt", "requirements-rl*.txt"):
            for path in LAB.glob(pattern):
                copy(path, out / path.relative_to(LAB))
        # Never redistribute personal projects, caches, training runs or private data.
        for folder in ("projects/basic", "projects/ppo", "projects/recurrent_ppo", "projects/staged_ppo",
                       "projects/trade_penalty", "projects/linear_q", "projects/monte_carlo", "examples/alternate"):
            for name in ("manifest.json", "algorithm.py"):
                copy(LAB / folder / name, out / folder / name)
            if (LAB / folder / "requirements.txt").is_file():
                copy(LAB / folder / "requirements.txt", out / folder / "requirements.txt")
        for recipe in ("shared-q", "multiscale", "ppo", "recurrent_ppo", "staged_ppo", "features"):
            copy(LAB / "recipes" / (recipe + ".json"), out / "recipes" / (recipe + ".json"))
        exe = out / "ArgosLab.exe"
        subprocess.run([compiler, "/nologo", "/codepage:65001", "/target:exe", "/optimize+", "/platform:x64", "/out:" + str(exe),
                        LAB / "windows/ArgosLab.cs"], check=True)
        subprocess.run([exe, "projects"], check=True, stdout=subprocess.PIPE, timeout=30,
                       cwd=tmp, env=clean_env())
        out.rename(target)
    print(target / "ArgosLab.exe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--quotes", type=Path, help="ARGOS checkout with read-only paper quote adapters")
    args = parser.parse_args()
    build(args.target, quotes=args.quotes)
