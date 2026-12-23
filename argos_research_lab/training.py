"""Controller-side admission, immutable policy snapshots and guarded tensor jobs."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import projects
from .runner import invoke


def priority():
    return any(Path(tempfile.gettempdir()).glob("argos-observe-*.active"))


def runtime():
    override = os.environ.get("ARGOS_LAB_PYTHON")
    if override:
        path = Path(override)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("ARGOS_LAB_PYTHON에 학습 전용 Python 절대 경로가 필요합니다.")
        return path
    rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    for parent in Path(__file__).resolve().parents[1:4]:
        path = parent / "local" / "rl-env" / rel
        if path.is_file():
            return path
    return Path(sys.executable)


@lru_cache(maxsize=4)
def _probe(path):
    code = """import json, torch, sys, psutil
print(json.dumps(dict(python=sys.version.split()[0], torch=str(torch.__version__),
    device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    vram_mb=torch.cuda.get_device_properties(0).total_memory//2**20 if torch.cuda.is_available() else 0,
    ram_mb=psutil.virtual_memory().total//2**20, cores=psutil.cpu_count() or 1)))"""
    try:
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive", "TEMP", "TMP") if k in os.environ}
        out = subprocess.check_output([str(path), "-I", "-B", "-c", code], timeout=45, env=env,
                                      stderr=subprocess.DEVNULL, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return json.loads(out)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("전용 Python과 torch, psutil 설치를 확인하세요.") from exc


def probe():
    return _probe(runtime()).copy()


def parameters(project, values, limits):
    config = dict(seed=42, epochs=project["options"].get("epochs", 3), width=32,
                  device="cpu", sampler="sequential", window=32, update_epochs=4, threads=1)
    budget = dict(ram_mb=8192, vram_mb=4096)
    if (type(values) is not dict or values.keys() - config.keys() or type(limits) is not dict
            or limits.keys() - budget.keys()):
        raise ValueError("학습 설정 또는 자원 한도 오류")
    config.update(values)
    budget.update(limits)
    for key, low, high in (("seed", 0, 2**31-1), ("epochs", project["options"].get("min_epochs", 1), 1000),
                           ("threads", 1, 16), ("window", 2, 100000), ("update_epochs", 1, 10)):
        if type(config[key]) is not int or not low <= config[key] <= high:
            raise ValueError("학습 설정 범위 오류 " + key)
    if (config["device"] not in ("cpu", "cuda") or type(config["width"]) is not int
            or config["width"] not in (8, 16, 32, 64, 128)
            or config["sampler"] not in ("sequential", "random_symbol", "random_window")
            or any(type(v) is not int or v < 1 for v in budget.values())):
        raise ValueError("장치, 너비, 표본 선택 또는 자원 한도를 확인하세요.")
    device = probe()
    if budget["ram_mb"] > device["ram_mb"] or config["threads"] > device["cores"]:
        raise ValueError("사용 가능한 RAM 또는 CPU 한도 초과")
    if config["device"] == "cuda" and budget["vram_mb"] > device["vram_mb"]:
        raise ValueError("GPU 또는 VRAM 한도 오류")
    return config, budget, device


def trusted(manager, spec):
    project = spec["project"]
    if projects.require_trusted(manager.workspace, manager.projects, project["id"]) != project:
        raise ValueError("승인한 프로젝트가 등록 버전과 다릅니다.")
    return projects.verified_sources(manager.projects, project)


def worker(manager, spec, frames, mode, *, progress=None, **kwargs):
    files = trusted(manager, spec)
    request = dict(project=spec["project"], mode=mode, training=spec["training"],
                   inputs=spec["inputs"],
                   external_dimension=(spec.get("features") or {}).get("dimension", 0),
                   account=spec["account"], frames=frames, limits=spec["limits"], **kwargs)
    environment = manager.environments.resolve(spec["project"], files, launch=True)
    if environment.lock != spec["environment"]["runtime"].get("project"):
        raise ValueError("학습 또는 추론에 사용할 프로젝트 환경이 변경됐습니다.")
    return invoke(files, request, progress, timeout=3600, runtime=runtime(), environment=environment)


def fit(manager, job, frames, pause_after=None, on_progress=None):
    spec, rid = job["spec"], job["id"]
    registry = manager.registry
    saved = manager.artifacts.load(job, "checkpoint") if "checkpoint" in job["detail"] else None
    done = saved["done"] if saved else 0
    last = {}

    def progress(n, total, metrics):
        nonlocal done, last
        if type(n) is not int or n != done + 1 or total != spec["training"]["epochs"] or n > total:
            raise ValueError("학습 순서가 다릅니다.")
        done, last = n, metrics
        if on_progress:
            on_progress(rid, done, total, metrics)
        current = registry.get(rid)
        if current["status"] == "running" and (n == pause_after or priority()):
            manager.request(rid, current["revision"], "pause")
            return False
        return current["status"] == "running"

    trained = worker(manager, spec, frames, "train", resume=saved, progress=progress)
    current = registry.get(rid)
    if current["status"] == "cancel_requested":
        manager._fail(rid)
        return None
    if "checkpoint" in trained and "policy" not in trained:
        if current["status"] != "pause_requested" or trained["checkpoint"]["done"] != done:
            raise ValueError("중단 시점 확인 실패")
        fingerprint = manager.artifacts.save(job, "checkpoint", trained["checkpoint"])
        registry.transition(rid, current["revision"], "paused", detail=dict(done=done, checkpoint=fingerprint))
        return None
    if done != spec["training"]["epochs"] or "policy" not in trained:
        raise ValueError("학습 완료 기록 누락")
    trained["usage"] = {k: last[k] for k in ("ram", "vram") if k in last}
    return trained
